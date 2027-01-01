"""Contains tests of the analytic RHF energy first derivatives."""

import numpy as np
import psi4
import pytest

from apyib.analytic_gradient import EnergyGradient
from apyib.fin_diff import compute_energy_derivative
from apyib.perturbations import (DIPOLE_MOMENT, EnergyDerivative, HESSIAN, MAGNETIC_FIELD_GRADIENT,
                                 NUCLEAR_GRADIENT)
from .test_034_energy_hessian import _phase_space_parameters
from ..data.molecules import moldict

VECTOR_POTENTIAL_GRADIENT = EnergyDerivative(name='vector potential gradient', stepped_parameters=('F_mom',), sign=+1)
MOMENTUM_GRADIENT = EnergyDerivative(name='nuclear momentum gradient', stepped_parameters=('P_nuc',), sign=+1)

# H2O/STO-3G is not at its minimum (largest gradient 9.7e-2), and the moldict H2O2 geometry is a minimum only for
# STO-3G, so 6-31G* gives it a gradient and tests the d-function integral derivatives as well.
CASES = [('H2O', 'STO-3G'), ('H2O2', '6-31G*')]


def _parameters(molecule='H2O', basis='STO-3G', freeze_core=False, **changes):
    parameters = {'geom': moldict[molecule], 'basis': basis, 'method': 'RHF', 'e_convergence': 1e-12,
                  'd_convergence': 1e-12, 'DIIS': True, 'freeze_core': freeze_core, 'F_el': [0.0, 0.0, 0.0],
                  'F_mag': [0.0, 0.0, 0.0], 'F_mom': [0.0, 0.0, 0.0], 'max_iterations': 120}
    parameters.update(changes)
    return parameters


def _psi4_scf(molecule, basis):
    # Psi4's analytic SCF gradient and dipole for the same energy (conventional integrals, as apyib uses).
    psi4.core.clean_options()
    psi4.set_options({'basis': basis, 'scf_type': 'pk', 'e_convergence': 1e-12, 'd_convergence': 1e-12})
    psi4.geometry(moldict[molecule])
    gradient, wfn = psi4.gradient('scf', return_wfn=True)
    return gradient.np.ravel(), np.array(wfn.variable('SCF DIPOLE'))


@pytest.mark.parametrize('molecule, basis', CASES)
def test_against_psi4(molecule, basis):
    psi4.core.be_quiet()
    gradient_ref, dipole_ref = _psi4_scf(molecule, basis)
    gradient = EnergyGradient(_parameters(molecule, basis))
    assert np.max(np.abs(gradient_ref)) > 1e-2
    assert np.max(np.abs(dipole_ref)) > 0.1
    assert np.max(np.abs(gradient.compute_gradient(NUCLEAR_GRADIENT) - gradient_ref)) < 1e-10
    assert np.max(np.abs(gradient.compute_gradient(DIPOLE_MOMENT) - dipole_ref)) < 1e-10


@pytest.mark.parametrize('derivative', [NUCLEAR_GRADIENT, DIPOLE_MOMENT], ids=['nuclear', 'dipole'])
def test_against_finite_difference(derivative):
    # Central difference, step 1e-4: truncation ~ h^2 times the third derivative, about 1e-8 here.
    psi4.core.be_quiet()
    parameters = _parameters()
    analytic = EnergyGradient(parameters).compute_gradient(derivative)
    finite_difference = compute_energy_derivative(parameters, derivative, (0.0001,))
    assert np.max(np.abs(analytic)) > 1e-2
    assert np.max(np.abs(analytic - finite_difference)) < 1e-7


def test_nuclear_first_derivative_by_hand():
    # E_nuc = sum_{A<B} Z_A Z_B / |R_A - R_B| - sum_A Z_A R_A.F, so at F = 0
    #   dE_nuc / dR_A = -sum_{B != A} Z_A Z_B (R_A - R_B) / |R_A - R_B|^3,   dE_nuc / dF = -sum_A Z_A R_A.
    psi4.core.be_quiet()
    gradient = EnergyGradient(_parameters())
    molecule = gradient.H.molecule
    R = np.array(molecule.geometry().np)
    Z = np.array([8.0, 1.0, 1.0])
    repulsion = np.zeros_like(R)
    for A in range(3):
        for B in range(3):
            if B != A:
                repulsion[A] -= Z[A] * Z[B] * (R[A] - R[B]) / np.linalg.norm(R[A] - R[B]) ** 3
    assert np.max(np.abs(repulsion)) > 0.1
    assert np.max(np.abs(gradient._nuclear_first_derivative('geom') - repulsion.ravel())) < 1e-12
    dipole_field = -(8.0 * R[0] + R[1] + R[2])
    assert np.max(np.abs(dipole_field)) > 0.1
    assert np.max(np.abs(gradient._nuclear_first_derivative('F_el') - dipole_field)) < 1e-12
    for key, size in (('F_mag', 3), ('F_mom', 3), ('P_nuc', 9)):
        assert np.array_equal(gradient._nuclear_first_derivative(key), np.zeros(size))


@pytest.mark.parametrize('derivative', [MAGNETIC_FIELD_GRADIENT, VECTOR_POTENTIAL_GRADIENT, MOMENTUM_GRADIENT],
                         ids=['magnetic', 'vector-potential', 'momentum'])
def test_imaginary_gradients_are_zero(derivative):
    # A closed-shell energy is even in each imaginary perturbation (time reversal), so its first derivative is zero.
    psi4.core.be_quiet()
    assert np.array_equal(EnergyGradient(_parameters()).compute_gradient(derivative),
                          np.zeros(9 if derivative is MOMENTUM_GRADIENT else 3))


@pytest.mark.parametrize('derivative', [MAGNETIC_FIELD_GRADIENT, VECTOR_POTENTIAL_GRADIENT],
                         ids=['magnetic', 'vector-potential'])
def test_imaginary_gradients_against_finite_difference(derivative):
    psi4.core.be_quiet()
    finite_difference = compute_energy_derivative(_parameters(), derivative, (0.0001,))
    assert np.max(np.abs(finite_difference)) < 1e-8


@pytest.mark.parametrize('key', ['F_mag', 'F_mom', 'P_nuc'])
def test_imaginary_electronic_terms_vanish(key):
    # The electronic part the code leaves out: dH/dx is i times a real antisymmetric matrix (Hermitian and
    # imaginary), so its occupied diagonal, the only part the skeleton sum reads, is zero although the matrix is not.
    # For the nuclear momentum dH/dP_A = -i Gamma_A / M_A; the checks below read Gamma_A itself, since 1/M_A ~ 1e-4.
    psi4.core.be_quiet()
    gradient = EnergyGradient(_phase_space_parameters())
    mo_basis_bundle = gradient._setup_mo_basis()
    o = mo_basis_bundle.o
    atoms = list(mo_basis_bundle.atoms) if key == 'P_nuc' else [None]
    for atom in atoms:
        F = gradient._skeleton_derivatives(mo_basis_bundle, key, atom=atom).F
        if key == 'P_nuc':
            F = F * gradient.phase_space_coupling.masses[atom]
        assert np.max(np.abs(F)) > 1e-2
        assert np.max(np.abs(F + F.swapaxes(1, 2))) < 1e-10
        for a in range(3):
            assert abs(gradient._skeleton_energy_derivative(o, gradient.wfn.eps, F[a][o, o])) < 1e-12


@pytest.mark.parametrize('derivative', [NUCLEAR_GRADIENT, DIPOLE_MOMENT], ids=['nuclear', 'dipole'])
def test_frozen_core_leaves_the_result_unchanged(derivative):
    psi4.core.be_quiet()
    all_electron = EnergyGradient(_parameters()).compute_gradient(derivative)
    frozen_core = EnergyGradient(_parameters(freeze_core=True)).compute_gradient(derivative)
    assert np.max(np.abs(all_electron - frozen_core)) < 1e-12


def test_raises():
    psi4.core.be_quiet()
    with pytest.raises(ValueError, match="computes first derivatives"):
        EnergyGradient(_parameters()).compute_gradient(HESSIAN)
    with pytest.raises(ValueError, match="F_el is nonzero"):
        EnergyGradient(_parameters(F_el=[0.0, 0.0, 1e-3])).compute_gradient(NUCLEAR_GRADIENT)
    with pytest.raises(NotImplementedError, match="GIAOs"):
        EnergyGradient(_parameters(magnetic_gauge_origin='GIAO')).compute_gradient(MAGNETIC_FIELD_GRADIENT)
