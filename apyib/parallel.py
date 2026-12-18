"""Contains functions for parallel finite-difference property computations."""

import numpy as np
import psi4
import multiprocessing as mp
from apyib.hamiltonian import Hamiltonian
from apyib.energy import energy
from apyib.hf_wfn import hf_wfn
from apyib.fin_diff import (DisplacedWavefunctions, compute_energy_derivative, displace,
                             _psi4_worker_init)
from apyib.fin_diff_tensors import FiniteDifferenceTensor
from apyib.utils import total_energy

_SPATIAL_METHODS = frozenset({'RHF', 'MP2', 'CID', 'CISD'})
_SO_METHODS = frozenset({'MP2_SO', 'CID_SO', 'CISD_SO'})


# ---------------------------------------------------------------------------
# Worker helpers — must be module-level so multiprocessing can pickle them. Each worker receives a deep copy of
# 'parameters' (a plain dict of scalars/lists) and returns only numpy objects; no Psi4 objects cross the process
# boundary. Energy-derivative workers live in fin_diff (evaluate_displaced_energies).
# ---------------------------------------------------------------------------

def _displacement_worker(parameters, unperturbed_C, key, component, step):
    """Run one displaced SCF for a finite-difference atomic tensor.

    Spawned workers receive only picklable objects. The unperturbed BasisSet is rebuilt here from parameters['geom']
    (cheap: no SCF, just shell data). The displaced geometry is returned as a string so the main process can rebuild
    the displaced BasisSet after all workers finish.

    Parameters
    ----------
    parameters : dict
        Calculation parameters at the reference geometry.
    unperturbed_C : ndarray
        MO coefficients at the reference geometry (for phase correction).
    key : str
        'geom' for a nuclear displacement, or the field key of the perturbation ('F_mag' for AATs, 'F_mom' for VG APTs).
    component : int
        Component stepped: 0 ... 3N-1 for 'geom', 0 ... 2 for a field.
    step : float
        Signed step size.

    Returns
    -------
    C : ndarray
        Phase-corrected MO coefficients at the displaced geometry or field.
    T_list : list
        Amplitude list at the displaced geometry or field.
    displaced_geom_str : str
        Psi4 geometry string at the displaced geometry.
    """
    import psi4 as _psi4
    from apyib.energy import phase_corrected_energy as _pce

    # Rebuild the unperturbed BasisSet from the reference geometry string.
    _psi4.core.clean_options()
    _psi4.set_options({'basis': parameters['basis']})
    _psi4.set_options({'freeze_core': parameters['freeze_core']})
    unperturbed_basis = _psi4.core.BasisSet.build(_psi4.geometry(parameters['geom']))

    params = displace(parameters, [(key, component, step)])
    _, T_list, C, _ = _pce(params, unperturbed_basis, unperturbed_C)
    return C, T_list, params['geom']


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_parallel_hessian(parameters, nuc_pert_strength, num_processes=4):
    """Compute the nuclear Hessian by central finite difference using a multiprocessing pool.

    Parameters
    ----------
    parameters : dict
        Calculation parameters.
    nuc_pert_strength : float
        Step size for nuclear coordinate displacements (bohr).
    num_processes : int, optional
        Number of worker processes (default 4).

    Returns
    -------
    hessian : ndarray, shape (3*natom, 3*natom)
        Second derivative of total energy w.r.t. nuclear coordinates [E_h / a_0^2].
    """
    return compute_energy_derivative(parameters, 'geom', nuc_pert_strength, 'geom', nuc_pert_strength,
                                     num_processes=num_processes)


def compute_parallel_apt(parameters, nuc_pert_strength, elec_pert_strength, num_processes=4):
    """Compute the atomic polar tensor by central finite difference using a multiprocessing pool.

    Parameters
    ----------
    parameters : dict
        Calculation parameters.
    nuc_pert_strength : float
        Step size for nuclear coordinate displacements (bohr).
    elec_pert_strength : float
        Step size for electric field perturbations (a.u.).
    num_processes : int, optional
        Number of worker processes (default 4).

    Returns
    -------
    P : ndarray, shape (3*natom, 3)
        Atomic polar tensor, P[alpha, beta] = -d^2E / (dR_alpha dF_beta).
    """
    return -compute_energy_derivative(parameters, 'geom', nuc_pert_strength, 'F_el', elec_pert_strength,
                                      num_processes=num_processes)


def compute_parallel_tensor(parameters, perturbation, nuc_pert_strength, field_pert_strength,
                            normalization='full', num_processes=4):
    """Compute a finite-difference atomic tensor with all displaced SCFs parallelized.

    All 2*(3N) nuclear and 6 field displacement SCFs are dispatched at once to spawned workers; each rebuilds the
    unperturbed BasisSet internally and returns only picklable objects. The main process rebuilds the displaced
    BasisSets, builds the tensor object, and dispatches the element contractions to a second spawned pool.

    Parameters
    ----------
    parameters : dict
        Calculation parameters. The field key of the perturbation is inserted as [0.0, 0.0, 0.0] if absent.
    perturbation : FieldPerturbation
        The field paired with the nuclear displacements (perturbations.MAGNETIC_FIELD for AATs,
        perturbations.VECTOR_POTENTIAL for VG APTs).
    nuc_pert_strength : float
        Step size for nuclear coordinate displacements (bohr).
    field_pert_strength : float
        Step size for the field perturbations (a.u.).
    normalization : str, optional
        Normalization convention passed to the element routines.
    num_processes : int, optional
        Number of worker processes for each multiprocessing pool (default 4).

    Returns
    -------
    electronic : ndarray, shape (3*natom, 3)
        Electronic part of the tensor.
    nuclear : ndarray, shape (3*natom, 3)
        Nuclear part of the tensor. The full tensor is electronic + nuclear.
    """
    parameters.setdefault(perturbation.field_key, [0.0, 0.0, 0.0])

    E_list, T_list, C, basis = energy(parameters)
    print("Total Energy: ", total_energy(E_list))

    H = Hamiltonian(parameters)
    wfn = hf_wfn(H)
    natom = H.molecule.natom()
    n = 3 * natom
    key = perturbation.field_key

    # Job order: nuc_pos[0..n-1], nuc_neg[0..n-1], field_pos[0..2], field_neg[0..2].
    jobs = ([(parameters, C, 'geom', alpha, sign * nuc_pert_strength) for sign in (+1, -1) for alpha in range(n)] +
            [(parameters, C, key, beta, sign * field_pert_strength) for sign in (+1, -1) for beta in range(3)])

    ctx = mp.get_context('spawn')
    with ctx.Pool(processes=num_processes, initializer=_psi4_worker_init) as pool:
        disp_results = pool.starmap(_displacement_worker, jobs)

    # Rebuild the displaced BasisSet objects from the geometry strings (no SCF). A field does not move the nuclei, so
    # the field-perturbed basis is the reference one.
    psi4.core.clean_options()
    psi4.set_options({'basis': parameters['basis']})
    psi4.set_options({'freeze_core': parameters['freeze_core']})
    nuc_pos, nuc_neg = disp_results[:n], disp_results[n:2*n]
    field_pos, field_neg = disp_results[2*n:2*n + 3], disp_results[2*n + 3:]
    displaced = DisplacedWavefunctions(
        nuc_pos_C=[r[0] for r in nuc_pos], nuc_neg_C=[r[0] for r in nuc_neg],
        nuc_pos_basis=[psi4.core.BasisSet.build(psi4.geometry(r[2])) for r in nuc_pos],
        nuc_neg_basis=[psi4.core.BasisSet.build(psi4.geometry(r[2])) for r in nuc_neg],
        nuc_pos_T=[r[1] for r in nuc_pos], nuc_neg_T=[r[1] for r in nuc_neg],
        field_pos_C=[r[0] for r in field_pos], field_neg_C=[r[0] for r in field_neg],
        field_pos_basis=[basis] * 3, field_neg_basis=[basis] * 3,
        field_pos_T=[r[1] for r in field_pos], field_neg_T=[r[1] for r in field_neg],
        nuc_pert_strength=nuc_pert_strength, field_pert_strength=field_pert_strength)

    # The tensor object keeps only numpy arrays, so it pickles for the second pool.
    tensor = FiniteDifferenceTensor(parameters, perturbation, wfn, C, basis, T_list, displaced)

    lab = [[a, b, normalization] for a in range(n) for b in range(3)]
    method = parameters['method']
    with ctx.Pool(processes=num_processes, initializer=_psi4_worker_init) as pool:
        if method in _SPATIAL_METHODS:
            elements = pool.starmap(tensor.compute_spatial_element, lab)
        elif method in _SO_METHODS:
            elements = pool.starmap(tensor.compute_SO_element, lab)
        else:
            raise ValueError(
                f"Unknown method '{method}' for parallel {perturbation.name} computation. "
                f"Spatial: {sorted(_SPATIAL_METHODS)}, SO: {sorted(_SO_METHODS)}"
            )

    electronic = np.reshape(np.real(np.array(elements)), (n, 3))
    nuclear = tensor.compute_nuclear_term()
    print(electronic, "\n")
    return electronic, nuclear
