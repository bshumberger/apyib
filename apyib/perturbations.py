"""Contains the descriptions of the perturbed parameters, the energy derivatives, and the fields of atomic tensors."""

from dataclasses import dataclass
from typing import Callable

import numpy as np

# Levi-Civita symbol epsilon[alpha, beta, gamma].
LEVI_CIVITA = np.array([[[0, 0, 0], [0, 0, 1], [0, -1, 0]],
                        [[0, 0, -1], [0, 0, 0], [1, 0, 0]],
                        [[0, 1, 0], [-1, 0, 0], [0, 0, 0]]])

# The parameters a finite difference can step, with the physical quantity each one holds. Nuclear positions and nuclear
# momenta have 3*natom components (atom = component // 3, direction = component % 3); the fields have three.
PERTURBED_PARAMETERS = {'geom': 'nuclear position',
                        'F_el': 'electric field',
                        'F_mag': 'magnetic field',
                        'F_mom': 'vector potential (momentum field)',
                        'P_nuc': 'nuclear momentum'}
PER_ATOM_PARAMETERS = frozenset({'geom', 'P_nuc'})

# The uniform fields, each a vector of three components. Like the nuclear momentum, each is optional: a field left
# out of the parameters, or set to None, is no field.
FIELD_PARAMETERS = ('F_el', 'F_mag', 'F_mom')


def get_field(parameters, key):
    """Return a field of the calculation as a vector, zero when it is not given.

    Parameters
    ----------
    parameters : dict
        Calculation parameters.
    key : str
        One of FIELD_PARAMETERS: 'F_el' (electric field), 'F_mag' (magnetic field), 'F_mom' (vector potential).

    Returns
    -------
    ndarray, shape (3,)
        The field in atomic units; zeros when the key is absent or None.

    Raises
    ------
    ValueError
        If key is not a field, or the field does not have three components.
    """
    if key not in FIELD_PARAMETERS:
        raise ValueError(f"'{key}' is not a field; the fields are {FIELD_PARAMETERS}.")
    value = parameters.get(key)
    if value is None:
        return np.zeros(3)
    field = np.asarray(value, dtype=float)
    if field.shape != (3,):
        raise ValueError(f"The {PERTURBED_PARAMETERS[key]} '{key}' must have three components, not shape {field.shape}.")
    return field


@dataclass(frozen=True)
class OrbitalResponse:
    """How a perturbation enters the coupled-perturbed Hartree-Fock (CPHF) equations.

    Attributes
    ----------
    name : str
        The physical perturbation, used in error messages.
    imaginary : bool
        Whether the derivative of the Hamiltonian, dH/d alpha, is purely imaginary (magnetic field, vector potential,
        nuclear momentum) rather than real (nuclear position, electric field). For a real reference the orbital
        response is then purely imaginary as well, U* = -U.
    basis_dependent : bool
        Whether the atomic orbitals depend on the perturbation, so that the skeleton overlap derivative S^alpha (and
        the skeleton two-electron derivatives in F^alpha) enter. True for nuclear displacements. For a magnetic field
        it is a choice: true for field-dependent (GIAO) orbitals, false for field-independent ones.

    Notes
    -----
    The general CPHF equation couples U and U*:

        sum_bj G_abij U_bj + sum_bj (2<ab|ij> - <ab|ji>) U*_bj = B_ai,
        G_abij = (eps_b - eps_j) delta_ab delta_ij + 2<aj|ib> - <aj|bi>,
        B_ai = -F^alpha_ai + S^alpha_ai eps_i + sum_jk S^alpha_jk (2<ak|ij> - <ak|ji>),

    with orthonormality U*_pq + U_qp + S^alpha_pq = 0. A real perturbation (U* = U) adds the two couplings, giving the
    orbital Hessian A'; an imaginary one (U* = -U) subtracts them, giving A''. For an imaginary perturbation the
    solver works with the imaginary parts of F^alpha and U, which are real matrices.
    """
    name: str
    imaginary: bool
    basis_dependent: bool


# How each perturbed parameter enters the CPHF equations, keyed like PERTURBED_PARAMETERS. The magnetic field is listed
# with field-independent orbitals (common gauge); GIAOs would be dataclasses.replace(..., basis_dependent=True).
ORBITAL_RESPONSE = {'geom': OrbitalResponse('nuclear position', imaginary=False, basis_dependent=True),
                    'F_el': OrbitalResponse('electric field', imaginary=False, basis_dependent=False),
                    'F_mag': OrbitalResponse('magnetic field', imaginary=True, basis_dependent=False),
                    'F_mom': OrbitalResponse('vector potential (momentum field)', imaginary=True,
                                             basis_dependent=False),
                    'P_nuc': OrbitalResponse('nuclear momentum', imaginary=True, basis_dependent=False)}


def compute_magnetic_gauge_origin(parameters):
    """Return the magnetic gauge origin R_O the Hamiltonian uses, in bohr.

    Parameters
    ----------
    parameters : dict
        Calculation parameters.

    Returns
    -------
    R_O : ndarray, shape (3,)
        parameters['gauge_origin'] when parameters['magnetic_gauge_origin'] is 'distributed-origin' and a gauge origin
        is given; the coordinate origin otherwise.

    Raises
    ------
    ValueError
        If a gauge origin is given without the distributed origin, where it would be ignored.

    Notes
    -----
    The one place the rule is written, so the electronic magnetic operator and every nuclear term measured from the
    gauge origin (the nuclear AAT, the nuclear magnetic moment) use the same R_O.
    """
    if parameters.get('gauge_origin') is None:
        return np.zeros(3)
    if parameters.get('magnetic_gauge_origin') != 'distributed-origin':
        raise ValueError(f"parameters['gauge_origin'] is used only with magnetic_gauge_origin='distributed-origin', "
                         f"not {parameters.get('magnetic_gauge_origin')!r}; the magnetic field would be measured from "
                         "the coordinate origin instead.")
    return np.asarray(parameters['gauge_origin'], dtype=float)


def compute_AAT_nuclear_term(geom, Z):
    """Compute the nuclear contribution to the atomic axial tensor.

    Parameters
    ----------
    geom : ndarray, shape (natom, 3)
        Nuclear positions (bohr) relative to the gauge origin.
    Z : ndarray, shape (natom,)
        Nuclear charges.

    Returns
    -------
    ndarray, shape (3 * natom, 3)
        J[lambda alpha][beta] = 1/4 sum_gamma epsilon[alpha, beta, gamma] R[lambda, gamma] Z[lambda].

    Notes
    -----
    The imaginary part of the nuclear term in the AAT definition, sum_gamma epsilon R i Z e / (4 hbar), in atomic units
    (Stephens, J. Phys. Chem. 89, 748 (1985); Amos, Jalkanen, and Stephens, J. Phys. Chem. 92, 5571 (1988), Eq. 15,
    written there in Gaussian units as i / (4 hbar c)). It depends on the gauge origin through R, as the electronic
    part does.
    """
    natom = len(Z)
    J = np.einsum('abg,lg,l->lab', LEVI_CIVITA, np.asarray(geom, dtype=float), np.asarray(Z, dtype=float)) / 4
    return J.reshape(3 * natom, 3)


def compute_VG_APT_nuclear_term(geom, Z):
    """Compute the nuclear contribution to the velocity-gauge atomic polar tensor.

    Parameters
    ----------
    geom : ndarray, shape (natom, 3)
        Nuclear positions (bohr). Unused: the term does not depend on position.
    Z : ndarray, shape (natom,)
        Nuclear charges.

    Returns
    -------
    ndarray, shape (3 * natom, 3)
        N[lambda alpha][beta] = Z[lambda] delta[alpha, beta].

    Notes
    -----
    The nuclear term Z e delta in the VG APT definition, in atomic units (Amos, Jalkanen, and Stephens, J. Phys. Chem.
    92, 5571 (1988), Eq. 3).
    """
    return np.kron(np.asarray(Z, dtype=float).reshape(-1, 1), np.eye(3))


@dataclass(frozen=True)
class FieldPerturbation:
    """The field paired with nuclear displacements to build an atomic tensor.

    Attributes
    ----------
    name : str
        Name of the tensor the field produces, used in printed output.
    field_key : str
        Key of the field strengths in the parameters dictionary; hamiltonian.py applies the operator for this key.
    overlap_prefactor : float
        Constant multiplying the imaginary part of the derivative overlap < dPsi/dR | dPsi/dF > in the tensor
        definition: 1 for the AAT, 2 for the VG APT, whose definition carries -2 i e hbar / m because it starts from
        the derivative of an expectation value (Amos, Jalkanen, and Stephens, J. Phys. Chem. 92, 5571 (1988), Eqs. 15
        and 14).
    compute_nuclear_term : callable
        Function of (geom, Z) returning the nuclear part of the tensor, shape (3 * natom, 3).

    Notes
    -----
    The finite-difference tensor is overlap_prefactor / (4 h_R h_F) times the imaginary part of the four-point
    central-difference overlap sum; the 1/(4 h_R h_F) is common to every field.
    """
    name: str
    field_key: str
    overlap_prefactor: float
    compute_nuclear_term: Callable


MAGNETIC_FIELD = FieldPerturbation(name='AAT', field_key='F_mag', overlap_prefactor=1,
                                   compute_nuclear_term=compute_AAT_nuclear_term)

VECTOR_POTENTIAL = FieldPerturbation(name='VG APT', field_key='F_mom', overlap_prefactor=2,
                                     compute_nuclear_term=compute_VG_APT_nuclear_term)


@dataclass(frozen=True)
class EnergyDerivative:
    """A first or second derivative of the total energy with respect to perturbed parameters.

    Attributes
    ----------
    name : str
        Name of the property, used in printed output and error messages.
    stepped_parameters : tuple of str
        One or two keys of PERTURBED_PARAMETERS, in the order of differentiation; the result is indexed the same way.
    sign : int
        +1 or -1 multiplying the energy derivative. -1 where the property is the derivative of a dipole, since a dipole
        is minus the energy derivative with respect to its field (mu = -dE/dF).
    """
    name: str
    stepped_parameters: tuple
    sign: int

    def __post_init__(self):
        if len(self.stepped_parameters) not in (1, 2):
            raise ValueError(f"{self.name}: an energy derivative steps one or two parameters, "
                             f"not {len(self.stepped_parameters)}.")
        for key in self.stepped_parameters:
            if key not in PERTURBED_PARAMETERS:
                raise ValueError(f"{self.name}: cannot step '{key}'; the perturbed parameters are "
                                 f"{sorted(PERTURBED_PARAMETERS)}.")
        if self.sign not in (+1, -1):
            raise ValueError(f"{self.name}: sign must be +1 or -1, not {self.sign}.")


# dE/dR [E_h / a_0], indexed by Cartesian coordinate 0 ... 3*natom-1.
NUCLEAR_GRADIENT = EnergyDerivative(name='nuclear gradient', stepped_parameters=('geom',), sign=+1)

# mu = -dE/dF, the dipole moment [e a_0], indexed by field direction.
DIPOLE_MOMENT = EnergyDerivative(name='dipole moment', stepped_parameters=('F_el',), sign=-1)

# dE/dH, indexed by field direction.
MAGNETIC_FIELD_GRADIENT = EnergyDerivative(name='magnetic field gradient', stepped_parameters=('F_mag',), sign=+1)

# d^2E/(dR dR) [E_h / a_0^2].
HESSIAN = EnergyDerivative(name='Hessian', stepped_parameters=('geom', 'geom'), sign=+1)

# P[alpha, beta] = d mu_beta / dR_alpha = -d^2E/(dR_alpha dF_beta), the length-gauge APT.
LENGTH_GAUGE_APT = EnergyDerivative(name='LG APT', stepped_parameters=('geom', 'F_el'), sign=-1)

# d^2E/(dP dP) for the phase-space Hamiltonian [E_h / (m_e a_0 / hbar)^2].
MOMENTUM_HESSIAN = EnergyDerivative(name='momentum Hessian', stepped_parameters=('P_nuc', 'P_nuc'), sign=+1)

# The nuclear-momentum derivative of the magnetic dipole, -d^2E/(dP_alpha dH_beta), for the phase-space Hamiltonian.
PHASE_SPACE_AAT = EnergyDerivative(name='phase-space AAT', stepped_parameters=('P_nuc', 'F_mag'), sign=-1)
