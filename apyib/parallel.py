"""Contains functions for parallel finite-difference property computations."""

import os
import copy
import numpy as np
import psi4
import multiprocessing as mp
from apyib.hamiltonian import Hamiltonian
from apyib.energy import energy
from apyib.hf_wfn import hf_wfn
from apyib.fin_diff import finite_difference, DisplacedWavefunctions
from apyib.fin_diff_tensors import FiniteDifferenceTensor
from apyib.utils import total_energy

_SPATIAL_METHODS = frozenset({'RHF', 'MP2', 'CID', 'CISD'})
_SO_METHODS = frozenset({'MP2_SO', 'CID_SO', 'CISD_SO'})


# ---------------------------------------------------------------------------
# Worker helpers — must be module-level so multiprocessing can pickle them.
#
# Design: each worker receives a deep copy of 'parameters' (a plain dict of
# scalars/lists — cheap to pickle) plus a small numpy array (geom_ref).
# The worker applies its specific displacement, calls energy(), and returns
# only a scalar.  No Psi4 objects cross the process boundary.
#
# _psi4_worker_init() runs once per spawned process before any job starts;
# it redirects Psi4 output to /dev/null so workers don't write to output.dat.
# ---------------------------------------------------------------------------

def _psi4_worker_init():
    """Redirect Psi4 output to /dev/null in each worker process."""
    import psi4 as _psi4
    _psi4.core.set_output_file(os.devnull, False)


def _hessian_worker(parameters, geom_ref, sa, alpha, sb, beta, h):
    """Return E(alpha displaced by sa*h, beta displaced by sb*h).

    sa, sb ∈ {+1, -1}.  alpha//3 is the atom index, alpha%3 is x/y/z.
    """
    import psi4 as _psi4
    from apyib.energy import energy as _energy
    from apyib.utils import total_energy as _te

    params = copy.deepcopy(parameters)
    mol = _psi4.geometry(params['geom'])
    geom = geom_ref.copy()
    geom[alpha // 3][alpha % 3] += sa * h
    geom[beta // 3][beta % 3] += sb * h
    mol.set_geometry(_psi4.core.Matrix.from_array(geom))
    params['geom'] = mol.create_psi4_string_from_molecule()
    E_list, _, _, _ = _energy(params)
    return _te(E_list)


def _apt_worker(parameters, geom_ref, sa, alpha, sb_field, beta_field, h_nuc, h_elec):
    """Return E(nuc_alpha displaced by sa*h_nuc, F_el[beta_field] += sb_field*h_elec).

    sa, sb_field ∈ {+1, -1}.  beta_field ∈ {0,1,2} for x/y/z field component.
    """
    import psi4 as _psi4
    from apyib.energy import energy as _energy
    from apyib.utils import total_energy as _te

    params = copy.deepcopy(parameters)
    mol = _psi4.geometry(params['geom'])
    geom = geom_ref.copy()
    geom[alpha // 3][alpha % 3] += sa * h_nuc
    mol.set_geometry(_psi4.core.Matrix.from_array(geom))
    params['geom'] = mol.create_psi4_string_from_molecule()
    params['F_el'][beta_field] += sb_field * h_elec
    E_list, _, _, _ = _energy(params)
    return _te(E_list)


def _displacement_worker(parameters, field_key, ref_geom_str, unperturbed_C,
                         disp_type, disp_idx, disp_sign, h):
    """Run one displaced SCF for a finite-difference atomic tensor.

    Spawned workers receive only picklable objects. The unperturbed BasisSet is rebuilt here from ``ref_geom_str``
    (cheap: no SCF, just shell data). The displaced geometry is returned as a string so the main process can rebuild
    the displaced BasisSet after all workers finish.

    Parameters
    ----------
    parameters : dict
        Calculation parameters.
    field_key : str
        Parameters key of the field paired with the nuclear displacements ('F_mag' for AATs, 'F_mom' for VG APTs).
    ref_geom_str : str
        Psi4 geometry string for the reference (unperturbed) geometry.
    unperturbed_C : ndarray
        MO coefficients at the reference geometry (for phase correction).
    disp_type : {'nuc', 'field'}
        A nuclear coordinate displacement or a field perturbation.
    disp_idx : int
        Displacement index: 0 ... 3N-1 for 'nuc', 0 ... 2 for 'field'.
    disp_sign : int
        +1 or -1.
    h : float
        Perturbation step size.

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

    params = copy.deepcopy(parameters)

    # Rebuild the unperturbed BasisSet from the reference geometry string.
    _psi4.core.clean_options()
    _psi4.set_options({'basis': params['basis']})
    _psi4.set_options({'freeze_core': params['freeze_core']})
    ref_mol = _psi4.geometry(ref_geom_str)
    unperturbed_basis = _psi4.core.BasisSet.build(ref_mol)

    # Apply the displacement.
    if disp_type == 'nuc':
        mol = _psi4.geometry(ref_geom_str)
        geom = mol.geometry().np.copy()
        geom[disp_idx // 3][disp_idx % 3] += disp_sign * h
        mol.set_geometry(_psi4.core.Matrix.from_array(geom))
        params['geom'] = mol.create_psi4_string_from_molecule()
    elif disp_type == 'field':
        params[field_key][disp_idx] += disp_sign * h
    else:
        raise ValueError(f"Unknown displacement type '{disp_type}'; expected 'nuc' or 'field'.")

    _, T_list, C, _ = _pce(params, unperturbed_basis, unperturbed_C)
    return C, T_list, params['geom']


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_parallel_hessian(parameters, nuc_pert_strength, num_processes=4):
    """Compute the nuclear Hessian by central FD using a multiprocessing pool.

    All 4*(3N)^2 displaced-geometry energy evaluations run in parallel.
    Each worker runs an independent Psi4 SCF (and post-HF if requested).

    Parameters
    ----------
    parameters : dict
        Calculation parameters.
    nuc_pert_strength : float
        Step size for nuclear coordinate displacements (Bohr).
    num_processes : int, optional
        Number of worker processes (default 4).

    Returns
    -------
    hessian : ndarray, shape (3*natom, 3*natom)
        Second derivative of total energy w.r.t. nuclear coordinates [E_h / a_0^2].
    """
    mol = psi4.geometry(parameters['geom'])
    natom = mol.natom()
    n = 3 * natom
    h = nuc_pert_strength
    geom_ref = mol.geometry().np.copy()

    # Enumerate all 4*(3N)^2 independent doubly-displaced-geometry energy
    # evaluations.  Each job is (sa, alpha, sb, beta) where sa/sb ∈ {+1,-1}.
    # List order: sa outer → alpha → sb → beta, giving flat index
    #   i = sa_idx*(2*n^2) + alpha*(2*n) + sb_idx*n + beta
    # which maps cleanly to reshape(2, n, 2, n) → E[sa_idx, alpha, sb_idx, beta].
    jobs = [(parameters, geom_ref, sa, alpha, sb, beta, h)
            for sa in (+1, -1) for alpha in range(n)
            for sb in (+1, -1) for beta in range(n)]

    # mp.get_context('spawn') starts fresh Python interpreters so Psi4 global
    # state is not shared; _psi4_worker_init suppresses file-based output.
    ctx = mp.get_context('spawn')
    with ctx.Pool(processes=num_processes, initializer=_psi4_worker_init) as pool:
        results = pool.starmap(_hessian_worker, jobs)

    # Reconstruct the four doubly-displaced energy tables and form the Hessian
    # by the same double central-difference formula as the serial version:
    #   H[a,b] = (E(+a,+b) - E(+a,-b) - E(-a,+b) + E(-a,-b)) / 4h^2
    E = np.array(results).reshape(2, n, 2, n)  # E[sa_idx, alpha, sb_idx, beta]
    return (E[0, :, 0, :] - E[0, :, 1, :] - E[1, :, 0, :] + E[1, :, 1, :]) / (4 * h**2)


def compute_parallel_apt(parameters, nuc_pert_strength, elec_pert_strength, num_processes=4):
    """Compute the atomic polar tensor by central FD using a multiprocessing pool.

    All 4*(3N)*3 displaced energy evaluations run in parallel.

    Parameters
    ----------
    parameters : dict
        Calculation parameters.
    nuc_pert_strength : float
        Step size for nuclear coordinate displacements (Bohr).
    elec_pert_strength : float
        Step size for electric field perturbations (a.u.).
    num_processes : int, optional
        Number of worker processes (default 4).

    Returns
    -------
    P : ndarray, shape (3*natom, 3)
        Atomic polar tensor.
    """
    mol = psi4.geometry(parameters['geom'])
    natom = mol.natom()
    n = 3 * natom
    h_nuc = nuc_pert_strength
    h_elec = elec_pert_strength
    geom_ref = mol.geometry().np.copy()

    # Enumerate all 4*(3N)*3 independent (nuc, field) displaced-energy jobs.
    # List order: sa → alpha → sb_field → beta_field
    # → reshape(2, n, 2, 3) → E[sa_idx, alpha, sb_field_idx, beta_field]
    jobs = [(parameters, geom_ref, sa, alpha, sb_field, beta_field, h_nuc, h_elec)
            for sa in (+1, -1) for alpha in range(n)
            for sb_field in (+1, -1) for beta_field in range(3)]

    ctx = mp.get_context('spawn')
    with ctx.Pool(processes=num_processes, initializer=_psi4_worker_init) as pool:
        results = pool.starmap(_apt_worker, jobs)

    # mu_beta = -dE/dF_beta; APT[alpha, beta] = dmu_beta/dR_alpha
    # P[a,b] = -(E(+a,+F_b) - E(+a,-F_b) - E(-a,+F_b) + E(-a,-F_b)) / 4*h_nuc*h_elec
    E = np.array(results).reshape(2, n, 2, 3)  # E[sa_idx, alpha, sb_field_idx, beta_field]
    pos_mu = -(E[0, :, 0, :] - E[0, :, 1, :]) / (2 * h_elec)
    neg_mu = -(E[1, :, 0, :] - E[1, :, 1, :]) / (2 * h_elec)
    return (pos_mu - neg_mu) / (2 * h_nuc)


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
    ref_geom_str = parameters['geom']
    key = perturbation.field_key

    # Job order: nuc_pos[0..n-1], nuc_neg[0..n-1], field_pos[0..2], field_neg[0..2].
    jobs = (
        [(parameters, key, ref_geom_str, C, 'nuc', alpha, +1, nuc_pert_strength) for alpha in range(n)] +
        [(parameters, key, ref_geom_str, C, 'nuc', alpha, -1, nuc_pert_strength) for alpha in range(n)] +
        [(parameters, key, ref_geom_str, C, 'field', beta, +1, field_pert_strength) for beta in range(3)] +
        [(parameters, key, ref_geom_str, C, 'field', beta, -1, field_pert_strength) for beta in range(3)]
    )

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
