"""Contains streamlined functions for finite difference procedures."""

import copy
import os
import multiprocessing as mp
from dataclasses import dataclass

import numpy as np
import psi4
from apyib.energy import energy, phase_corrected_energy
from apyib.utils import total_energy
from apyib.perturbations import PERTURBED_PARAMETERS, PER_ATOM_PARAMETERS, get_field


@dataclass
class DisplacedWavefunctions:
    """The wavefunctions at the displaced geometries and fields of a finite-difference atomic tensor.

    Attributes
    ----------
    nuc_pos_C, nuc_neg_C : list of ndarray
        MO coefficients at the +/- nuclear displacements, indexed by Cartesian coordinate 0 ... 3*natom-1.
    nuc_pos_basis, nuc_neg_basis : list of psi4.core.BasisSet
        Basis sets at the +/- nuclear displacements.
    nuc_pos_T, nuc_neg_T : list
        Amplitude lists at the +/- nuclear displacements.
    field_pos_C, field_neg_C : list of ndarray
        MO coefficients at the +/- field perturbations, indexed by field direction 0, 1, 2.
    field_pos_basis, field_neg_basis : list of psi4.core.BasisSet
        Basis sets at the +/- field perturbations (the reference basis: a field does not move the nuclei).
    field_pos_T, field_neg_T : list
        Amplitude lists at the +/- field perturbations.
    nuc_pert_strength : float
        Step size for the nuclear displacements (bohr).
    field_pert_strength : float
        Step size for the field perturbations (a.u.).
    """
    nuc_pos_C: list
    nuc_neg_C: list
    nuc_pos_basis: list
    nuc_neg_basis: list
    nuc_pos_T: list
    nuc_neg_T: list
    field_pos_C: list
    field_neg_C: list
    field_pos_basis: list
    field_neg_basis: list
    field_pos_T: list
    field_neg_T: list
    nuc_pert_strength: float
    field_pert_strength: float


def count_components(parameters, key):
    """Return the number of components of a perturbed parameter.

    Parameters
    ----------
    parameters : dict
        Calculation parameters.
    key : str
        A key of perturbations.PERTURBED_PARAMETERS.

    Returns
    -------
    int
        3*natom for nuclear positions and momenta, 3 for the fields.
    """
    if key not in PERTURBED_PARAMETERS:
        raise ValueError(f"Cannot step '{key}'; the perturbed parameters are {sorted(PERTURBED_PARAMETERS)}.")
    if key in PER_ATOM_PARAMETERS:
        return 3 * psi4.geometry(parameters['geom']).natom()
    return 3


def displace(parameters, steps):
    """Return a copy of the parameters with every step applied.

    Parameters
    ----------
    parameters : dict
        Calculation parameters at the reference point. They are not modified.
    steps : list of (str, int, float)
        (key, component, signed step) for each step. Two steps on the same component add.

    Returns
    -------
    displaced : dict
        Deep copy of parameters with the steps applied.

    Notes
    -----
    Nuclear steps are added to the reference Cartesian geometry (bohr) and only then written back as a Psi4 geometry
    string, so a doubly displaced geometry carries no rounding from an intermediate string. A nuclear momentum step on
    parameters without P_nuc starts from zero momentum on every atom, and a field step on parameters without that field starts from zero field.
    """
    displaced = copy.deepcopy(parameters)
    nuclear_steps = []
    for key, component, step in steps:
        n = count_components(parameters, key)
        if not 0 <= component < n:
            raise ValueError(f"Component {component} of '{key}' is out of range; '{key}' has {n} components.")
        if key == 'geom':
            nuclear_steps.append((component, step))
            continue
        if key == 'P_nuc':
            if displaced.get('P_nuc') is None:
                displaced['P_nuc'] = [[0.0, 0.0, 0.0] for _ in range(n // 3)]
            displaced['P_nuc'][component // 3][component % 3] += step
        else:
            # A field left out of the parameters starts from zero, as the nuclear momentum does.
            field = list(get_field(displaced, key))
            field[component] += step
            displaced[key] = field

    if nuclear_steps:
        molecule = psi4.geometry(parameters['geom'])
        geom = np.copy(molecule.geometry().np)
        for component, step in nuclear_steps:
            geom[component // 3][component % 3] += step
        molecule.set_geometry(psi4.core.Matrix.from_array(geom))
        displaced['geom'] = molecule.create_psi4_string_from_molecule()
    return displaced


def _psi4_worker_init():
    """Redirect Psi4 output to /dev/null in each spawned worker process."""
    import psi4 as _psi4
    _psi4.core.set_output_file(os.devnull, False)


def _displaced_energy(parameters, steps, print_level=0):
    # Module level so a spawned worker can unpickle it.
    E_list, _, _, _ = energy(displace(parameters, steps), print_level=print_level)
    return total_energy(E_list)


def evaluate_displaced_energies(parameters, step_lists, num_processes=1, print_level=0):
    """Return the total energy at each displaced point.

    Parameters
    ----------
    parameters : dict
        Calculation parameters at the reference point.
    step_lists : list of list of (str, int, float)
        The steps defining each displaced point (see displace).
    num_processes : int, optional
        1 (default) evaluates the points in this process; more spreads them over spawned worker processes, each with
        its own Psi4.
    print_level : int, optional
        Passed to energy (default 0).

    Returns
    -------
    ndarray, shape (len(step_lists),)
        Total energies in the order of step_lists.
    """
    jobs = [(parameters, steps, print_level) for steps in step_lists]
    if num_processes == 1:
        return np.array([_displaced_energy(*job) for job in jobs])
    ctx = mp.get_context('spawn')
    with ctx.Pool(processes=num_processes, initializer=_psi4_worker_init) as pool:
        return np.array(pool.starmap(_displaced_energy, jobs))


def central_difference(pos_value, neg_value, step):
    """Return (pos_value - neg_value) / (2 step), the central-difference first derivative."""
    return (pos_value - neg_value) / (2 * step)


def _differentiate_energy(parameters, keys, steps, components, num_processes, print_level):
    # Plain central-difference derivative of the energy over the given components (no sign).
    if len(keys) == 1:
        (key,), (step,), (comps,) = keys, steps, components
        step_lists = [[(key, a, sign * step)] for sign in (+1, -1) for a in comps]
        E = evaluate_displaced_energies(parameters, step_lists, num_processes, print_level)
        E = E.reshape(2, len(comps))
        return central_difference(E[0], E[1], step)

    (first_key, second_key), (first_step, second_step), (first_comps, second_comps) = keys, steps, components
    step_lists = [[(first_key, a, sign_a * first_step), (second_key, b, sign_b * second_step)]
                  for sign_a in (+1, -1) for a in first_comps
                  for sign_b in (+1, -1) for b in second_comps]
    E = evaluate_displaced_energies(parameters, step_lists, num_processes, print_level)
    E = E.reshape(2, len(first_comps), 2, len(second_comps))
    first_derivative_in_b = central_difference(E[:, :, 0, :], E[:, :, 1, :], second_step)
    return central_difference(first_derivative_in_b[0], first_derivative_in_b[1], first_step)


def compute_energy_derivative(parameters, derivative, steps, components=None, distributed_origin=False,
                              num_processes=1, print_level=0):
    """Compute a first or second derivative of the total energy by central differences.

    Parameters
    ----------
    parameters : dict
        Calculation parameters at the reference point. They are not modified.
    derivative : EnergyDerivative
        The property, e.g. perturbations.HESSIAN, LENGTH_GAUGE_APT, PHASE_SPACE_AAT.
    steps : sequence of float
        One step size per stepped parameter, in the order of derivative.stepped_parameters.
    components : sequence of (sequence of int or None), optional
        Components to differentiate by, one entry per stepped parameter; None (default) takes all of them.
    distributed_origin : bool, optional
        Stephens's distributed-origin gauge: the rows of atom A are differentiated with the magnetic gauge origin
        (parameters['gauge_origin']) on atom A. Needs a magnetic field among the stepped parameters, a per-atom first
        stepped parameter, and parameters['magnetic_gauge_origin'] == 'distributed-origin'. Default False.
    num_processes : int, optional
        Number of worker processes (default 1, serial).
    print_level : int, optional
        Passed to energy (default 0).

    Returns
    -------
    ndarray, shape (n_first,) or (n_first, n_second)
        derivative.sign times dE/dx_a, or times d^2E/(dx_a dx_b).

    Notes
    -----
    The second derivative is the central difference in x_a of the central difference in x_b,
        d^2E/(dx_a dx_b) = [ (E(+a,+b) - E(+a,-b)) / 2h_b - (E(-a,+b) - E(-a,-b)) / 2h_b ] / 2h_a,
    evaluated in that nesting. When a and b are the same coordinate the two steps add, giving the wide stencil
    (E(+2h) - 2E(0) + E(-2h)) / 4h^2.
    """
    keys = derivative.stepped_parameters
    if len(steps) != len(keys):
        raise ValueError(f"{derivative.name} steps {keys}, so it needs {len(keys)} step sizes, not {len(steps)}.")
    if components is None:
        components = [None] * len(keys)
    if len(components) != len(keys):
        raise ValueError(f"{derivative.name} steps {keys}, so components needs {len(keys)} entries.")
    components = [list(range(count_components(parameters, key))) if comps is None else list(comps)
                  for key, comps in zip(keys, components)]

    if not distributed_origin:
        return derivative.sign * _differentiate_energy(parameters, keys, steps, components, num_processes, print_level)

    if 'F_mag' not in keys or keys[0] not in PER_ATOM_PARAMETERS:
        raise ValueError(f"The distributed origin needs a magnetic field and a per-atom first parameter; "
                         f"{derivative.name} steps {keys}.")
    # hamiltonian.py moves the magnetic gauge origin only under this setting; without it every row would silently get
    # the common origin.
    if parameters.get('magnetic_gauge_origin') != 'distributed-origin':
        raise ValueError("The distributed origin requires parameters['magnetic_gauge_origin'] == 'distributed-origin'.")
    geom, _, _, _, _ = psi4.geometry(parameters['geom']).to_arrays()
    rows = {}
    for A in dict.fromkeys(a // 3 for a in components[0]):
        rows_A = [a for a in components[0] if a // 3 == A]
        parameters_A = dict(parameters, gauge_origin=list(geom[A]))
        block = _differentiate_energy(parameters_A, keys, steps, [rows_A] + components[1:], num_processes,
                                      print_level)
        rows.update(zip(rows_A, block))
    return derivative.sign * np.array([rows[a] for a in components[0]])


class finite_difference(object):
    """Collects the phase-aligned wavefunctions at displaced geometries and fields, for AATs and VG APTs."""

    def __init__(self, parameters, unperturbed_basis, unperturbed_C):
        """Store the reference wavefunction used to align the phases of the displaced ones.

        Parameters
        ----------
        parameters : dict
            Calculation parameters.
        unperturbed_basis : psi4.core.BasisSet
            Basis set at the reference (unperturbed) geometry.
        unperturbed_C : ndarray
            MO coefficient matrix at the reference geometry.
        """
        self.parameters = parameters
        self.unperturbed_basis = unperturbed_basis
        self.unperturbed_C = unperturbed_C

    def compute_displaced_states(self, key, pert_strength):
        """Solve the phase-corrected wavefunction at +/- a step along every component of one perturbed parameter.

        Parameters
        ----------
        key : str
            A key of PERTURBED_PARAMETERS.
        pert_strength : float
            Step size.

        Returns
        -------
        E : ndarray, shape (2, n)
            Total energies at the + (row 0) and - (row 1) steps. Real for a real calculation; complex when the
            displaced Hamiltonian is complex (a magnetic field or nuclear momentum), with the imaginary part kept.
        C, basis, T : (list, list)
            (+ steps, - steps) lists of MO coefficients, basis sets, and amplitude lists, indexed by component.
        """
        # phase_corrected_energy aligns the MO phases of each displaced wavefunction with the reference.
        n = count_components(self.parameters, key)
        # The energies are collected first so the array takes their type: preallocating a real array would drop the
        # imaginary part of a complex energy, and a complex one would make every real calculation complex.
        E = [[None] * n, [None] * n]
        C, basis, T = ([[None] * n, [None] * n] for _ in range(3))
        for s, sign in enumerate((+1, -1)):
            for component in range(n):
                displaced = displace(self.parameters, [(key, component, sign * pert_strength)])
                E_list, T[s][component], C[s][component], basis[s][component] = phase_corrected_energy(
                    displaced, self.unperturbed_basis, self.unperturbed_C)
                E[s][component] = total_energy(E_list)
        return np.array(E), C, basis, T

    def compute_displaced_wavefunctions(self, perturbation, nuc_pert_strength, field_pert_strength):
        """Compute the displaced wavefunctions for a finite-difference atomic tensor.

        Parameters
        ----------
        perturbation : FieldPerturbation
            The field paired with the nuclear displacements (perturbations.MAGNETIC_FIELD for AATs,
            perturbations.VECTOR_POTENTIAL for VG APTs).
        nuc_pert_strength : float
            Step size for nuclear coordinate displacements (bohr).
        field_pert_strength : float
            Step size for the field perturbations (a.u.).

        Returns
        -------
        DisplacedWavefunctions
            Phase-corrected MO coefficients, amplitude lists, and basis sets at every +/- nuclear displacement and
            +/- field perturbation, with the two step sizes.
        """
        _, nuc_C, nuc_basis, nuc_T = self.compute_displaced_states('geom', nuc_pert_strength)
        _, field_C, field_basis, field_T = self.compute_displaced_states(perturbation.field_key, field_pert_strength)
        return DisplacedWavefunctions(nuc_C[0], nuc_C[1], nuc_basis[0], nuc_basis[1], nuc_T[0], nuc_T[1],
                                      field_C[0], field_C[1], field_basis[0], field_basis[1], field_T[0], field_T[1],
                                      nuc_pert_strength, field_pert_strength)
