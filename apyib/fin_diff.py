"""Contains streamlined functions for finite difference procedures."""

import copy
import os
import multiprocessing as mp
from dataclasses import dataclass

import numpy as np
import psi4
from apyib.energy import energy, phase_corrected_energy
from apyib.utils import total_energy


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


# The parameters a finite difference can step, with the physical quantity each one holds. Nuclear positions and nuclear
# momenta have 3*natom components (atom = component // 3, direction = component % 3); the fields have three.
PERTURBED_PARAMETERS = {'geom': 'nuclear position',
                        'F_el': 'electric field',
                        'F_mag': 'magnetic field',
                        'F_mom': 'vector potential (momentum field)',
                        'P_nuc': 'nuclear momentum'}
_PER_ATOM_PARAMETERS = frozenset({'geom', 'P_nuc'})


def count_components(parameters, key):
    """Return the number of components of a perturbed parameter.

    Parameters
    ----------
    parameters : dict
        Calculation parameters.
    key : str
        A key of PERTURBED_PARAMETERS.

    Returns
    -------
    int
        3*natom for nuclear positions and momenta, 3 for the fields.
    """
    if key not in PERTURBED_PARAMETERS:
        raise ValueError(f"Cannot step '{key}'; the perturbed parameters are {sorted(PERTURBED_PARAMETERS)}.")
    if key in _PER_ATOM_PARAMETERS:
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
    parameters without P_nuc starts from zero momentum on every atom.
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
            # The nuclear momentum enters the energy only through the phase-space Hamiltonian; stepping it in any other
            # Hamiltonian would return a zero derivative with no error.
            if displaced.get('hamiltonian') != 'phase-space':
                raise ValueError("Stepping the nuclear momentum P_nuc requires parameters['hamiltonian'] == 'phase-space'.")
            if displaced.get('P_nuc') is None:
                displaced['P_nuc'] = [[0.0, 0.0, 0.0] for _ in range(n // 3)]
            displaced['P_nuc'][component // 3][component % 3] += step
        else:
            displaced[key][component] += step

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


def compute_energy_derivative(parameters, first_key, first_step, second_key=None, second_step=None,
                              first_components=None, second_components=None, num_processes=1, print_level=0):
    """Compute a first or second derivative of the total energy by central differences.

    Parameters
    ----------
    parameters : dict
        Calculation parameters at the reference point. They are not modified.
    first_key, second_key : str
        Keys of PERTURBED_PARAMETERS to differentiate by. second_key None gives a first derivative.
    first_step, second_step : float
        Step sizes, in the units of the parameter.
    first_components, second_components : sequence of int, optional
        Components to differentiate by (default all).
    num_processes : int, optional
        Number of worker processes (default 1, serial).
    print_level : int, optional
        Passed to energy (default 0).

    Returns
    -------
    ndarray, shape (n_first,) or (n_first, n_second)
        dE/dx_a, or d^2E/(dx_a dx_b).

    Notes
    -----
    The second derivative is the central difference in x_a of the central difference in x_b,
        d^2E/(dx_a dx_b) = [ (E(+a,+b) - E(+a,-b)) / 2h_b - (E(-a,+b) - E(-a,-b)) / 2h_b ] / 2h_a,
    evaluated in that nesting. When a and b are the same coordinate the two steps add, giving the wide stencil
    (E(+2h) - 2E(0) + E(-2h)) / 4h^2.
    """
    if first_components is None:
        first_components = range(count_components(parameters, first_key))
    if second_key is None:
        step_lists = [[(first_key, a, sign * first_step)] for sign in (+1, -1) for a in first_components]
        E = evaluate_displaced_energies(parameters, step_lists, num_processes, print_level)
        E = E.reshape(2, len(first_components))
        return central_difference(E[0], E[1], first_step)

    if second_components is None:
        second_components = range(count_components(parameters, second_key))
    step_lists = [[(first_key, a, sign_a * first_step), (second_key, b, sign_b * second_step)]
                  for sign_a in (+1, -1) for a in first_components
                  for sign_b in (+1, -1) for b in second_components]
    E = evaluate_displaced_energies(parameters, step_lists, num_processes, print_level)
    E = E.reshape(2, len(first_components), 2, len(second_components))
    first_derivative_in_b = central_difference(E[:, :, 0, :], E[:, :, 1, :], second_step)
    return central_difference(first_derivative_in_b[0], first_derivative_in_b[1], first_step)


class finite_difference(object):
    """Finite difference driver for energy derivatives and the displaced wavefunctions of AATs and VG APTs."""

    def __init__(self, parameters, unperturbed_basis, unperturbed_C):
        """Store reference geometry data needed for displaced-geometry calculations.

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
        self.molecule = psi4.geometry(self.parameters['geom'])
        self.geom = self.molecule.geometry().np
        self.natom = self.molecule.natom()
        self.unperturbed_basis = unperturbed_basis
        self.unperturbed_C = unperturbed_C

    def compute_Hessian(self, nuc_pert_strength):
        """Compute the nuclear Hessian by central finite difference.

        Parameters
        ----------
        nuc_pert_strength : float
            Step size for nuclear coordinate displacements (bohr).

        Returns
        -------
        hessian : ndarray, shape (3*natom, 3*natom)
            Second derivative of total energy w.r.t. nuclear coordinates [E_h / a_0^2].
        """
        return compute_energy_derivative(self.parameters, 'geom', nuc_pert_strength, 'geom', nuc_pert_strength)

    def compute_APT(self, nuc_pert_strength, elec_pert_strength):
        """Compute the atomic polar tensor by central finite difference.

        Parameters
        ----------
        nuc_pert_strength : float
            Step size for nuclear coordinate displacements (bohr).
        elec_pert_strength : float
            Step size for electric field perturbations (a.u.).

        Returns
        -------
        P : ndarray, shape (3*natom, 3)
            Atomic polar tensor, P[alpha, beta] = d mu_beta / dR_alpha = -d^2E / (dR_alpha dF_beta).
        """
        return -compute_energy_derivative(self.parameters, 'geom', nuc_pert_strength, 'F_el', elec_pert_strength)

    def compute_momentum_Hessian(self, mom_pert_strength):
        """Compute the phase-space momentum Hessian by central finite difference.

        Requires parameters['hamiltonian'] == 'phase-space'.

        Parameters
        ----------
        mom_pert_strength : float
            Step size for nuclear momentum perturbations (a.u.).

        Returns
        -------
        mom_Hessian : ndarray, shape (3*natom, 3*natom)
            Second derivative of total energy w.r.t. nuclear momenta [E_h / (m_e a_0 / hbar)^2].
        """
        return compute_energy_derivative(self.parameters, 'P_nuc', mom_pert_strength, 'P_nuc', mom_pert_strength)

    def compute_ps_AAT(self, mag_pert_strength, mom_pert_strength, print_level=0):
        """Compute phase-space AATs by finite difference w.r.t. magnetic field and nuclear momentum.

        Requires parameters['hamiltonian'] == 'phase-space'.

        Parameters
        ----------
        mag_pert_strength : float
            Step size for magnetic field perturbations (a.u.).
        mom_pert_strength : float
            Step size for nuclear momentum perturbations (a.u.).
        print_level : int, optional
            Verbosity level (default 0).

        Returns
        -------
        ps_AAT : ndarray, shape (3*natom, 3)
            Phase-space atomic axial tensor, the nuclear-momentum derivative of the magnetic dipole -dE/dH.
        """
        return -compute_energy_derivative(self.parameters, 'P_nuc', mom_pert_strength, 'F_mag', mag_pert_strength,
                                          print_level=print_level)

    def compute_ps_DO_AAT(self, mag_pert_strength, mom_pert_strength, print_level=0):
        """Compute phase-space AATs using the distributed-origin magnetic gauge.

        Requires parameters['hamiltonian'] == 'phase-space'.

        Parameters
        ----------
        mag_pert_strength : float
            Step size for magnetic field perturbations (a.u.).
        mom_pert_strength : float
            Step size for nuclear momentum perturbations (a.u.).
        print_level : int, optional
            Verbosity level (default 0).

        Returns
        -------
        ps_AAT : ndarray, shape (3*natom, 3)
            Distributed-origin phase-space atomic axial tensor.

        Notes
        -----
        In Stephens's distributed-origin gauge the rows of atom A are computed with the magnetic gauge origin on
        atom A, so each atom's three rows are a separate derivative with parameters['gauge_origin'] at that atom.
        """
        geom, _, _, _, _ = self.molecule.to_arrays()
        rows = []
        for A in range(self.natom):
            parameters_A = dict(self.parameters, gauge_origin=list(geom[A]))
            rows.append(-compute_energy_derivative(parameters_A, 'P_nuc', mom_pert_strength, 'F_mag', mag_pert_strength,
                                                   first_components=range(3 * A, 3 * A + 3), print_level=print_level))
        return np.concatenate(rows)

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
            Total energies at the + (row 0) and - (row 1) steps.
        C, basis, T : (list, list)
            (+ steps, - steps) lists of MO coefficients, basis sets, and amplitude lists, indexed by component.
        """
        # phase_corrected_energy aligns the MO phases of each displaced wavefunction with the reference.
        n = count_components(self.parameters, key)
        E = np.zeros((2, n))
        C, basis, T = ([[None] * n, [None] * n] for _ in range(3))
        for s, sign in enumerate((+1, -1)):
            for component in range(n):
                displaced = displace(self.parameters, [(key, component, sign * pert_strength)])
                E_list, T[s][component], C[s][component], basis[s][component] = phase_corrected_energy(
                    displaced, self.unperturbed_basis, self.unperturbed_C)
                E[s][component] = total_energy(E_list)
        return E, C, basis, T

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

    def compute_Nuclear_Gradient(self, nuc_pert_strength):
        """Compute the nuclear energy gradient by central finite difference.

        Parameters
        ----------
        nuc_pert_strength : float
            Step size for nuclear coordinate displacements (bohr).

        Returns
        -------
        gradient : ndarray, shape (natom, 3)
            First derivative of total energy w.r.t. nuclear coordinates [E_h / a_0].
        nuc_pos_C, nuc_neg_C : list of ndarray
            Displaced MO coefficient matrices.
        nuc_pos_basis, nuc_neg_basis : list
            Displaced Psi4 basis set objects.
        nuc_pos_T, nuc_neg_T : list
            Displaced amplitude lists.
        """
        E, C, basis, T = self.compute_displaced_states('geom', nuc_pert_strength)
        gradient = central_difference(E[0], E[1], nuc_pert_strength).reshape(self.natom, 3)
        return gradient, C[0], C[1], basis[0], basis[1], T[0], T[1]

    def compute_Magnetic_Field_Gradient(self, mag_pert_strength):
        """Compute the magnetic field energy gradient by central finite difference.

        Parameters
        ----------
        mag_pert_strength : float
            Step size for magnetic field perturbations (a.u.).

        Returns
        -------
        gradient : ndarray, shape (3,)
        mag_pos_C, mag_neg_C : list of ndarray
        mag_pos_basis, mag_neg_basis : list
        mag_pos_T, mag_neg_T : list
        """
        E, C, basis, T = self.compute_displaced_states('F_mag', mag_pert_strength)
        gradient = central_difference(E[0], E[1], mag_pert_strength)
        return gradient, C[0], C[1], basis[0], basis[1], T[0], T[1]
