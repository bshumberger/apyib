"""Contains the descriptions of the fields that are paired with nuclear displacements in atomic tensors."""

from dataclasses import dataclass
from typing import Callable

import numpy as np

# Levi-Civita symbol epsilon[alpha, beta, gamma].
LEVI_CIVITA = np.array([[[0, 0, 0], [0, 0, 1], [0, -1, 0]],
                        [[0, 0, -1], [0, 0, 0], [1, 0, 0]],
                        [[0, 1, 0], [-1, 0, 0], [0, 0, 0]]])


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
    The imaginary part of the nuclear term in the AAT definition, sum_gamma epsilon R i Z / (4 hbar), in atomic units
    (lgoi_hf_vcd/theory.tex, line 54). It depends on the gauge origin through R, as the electronic part does.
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
    The nuclear term Z e delta in the VG APT definition, in atomic units (lgoi_hf_vcd/theory.tex, line 117).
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
        definition: 1 for the AAT (theory.tex, line 51), 2 for the VG APT, whose definition carries -2 i e hbar / m
        (theory.tex, line 117) because it starts from the derivative of an expectation value.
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
