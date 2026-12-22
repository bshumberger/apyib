"""Contains tests of the analytic RHF energy second derivatives."""

import numpy as np
import pytest

from apyib.analytic_hessian import EnergyHessian
from apyib.fin_diff import compute_energy_derivative
from apyib.perturbations import (EnergyDerivative, HESSIAN, LENGTH_GAUGE_APT, MOMENTUM_HESSIAN, NUCLEAR_GRADIENT,
                                 PHASE_SPACE_AAT)
from ..data.molecules import moldict

POLARIZABILITY = EnergyDerivative(name='polarizability', stepped_parameters=('F_el', 'F_el'), sign=-1)


def _parameters(freeze_core=False, **changes):
    parameters = {'geom': moldict['H2O'], 'basis': 'STO-3G', 'method': 'RHF', 'e_convergence': 1e-13,
                  'd_convergence': 1e-13, 'DIIS': True, 'freeze_core': freeze_core, 'F_el': [0.0, 0.0, 0.0],
                  'F_mag': [0.0, 0.0, 0.0], 'F_mom': [0.0, 0.0, 0.0], 'max_iterations': 200}
    parameters.update(changes)
    return parameters


@pytest.mark.parametrize('orbitals', ['non-canonical', 'canonical'])
@pytest.mark.parametrize('derivative', [HESSIAN, LENGTH_GAUGE_APT])
def test_frozen_core_leaves_the_result_unchanged(derivative, orbitals):
    # The RHF energy does not depend on a frozen core, so neither does any of its derivatives.
    without = EnergyHessian(_parameters()).compute_hessian(derivative, orbitals)
    with_frozen_core = EnergyHessian(_parameters(freeze_core=True)).compute_hessian(derivative, orbitals)
    assert np.max(np.abs(with_frozen_core - without)) < 1e-12


@pytest.mark.parametrize('derivative', [HESSIAN, LENGTH_GAUGE_APT])
def test_canonical_and_non_canonical_agree(derivative):
    # The RHF energy is unchanged by rotations among the occupied (or virtual) orbitals, so the choice of the dependent
    # pairs cannot change its derivatives. The smallest orbital gap in H2O/STO-3G is 4.9e-2 E_h, so the canonical
    # response stays small.
    hessian = EnergyHessian(_parameters())
    difference = hessian.compute_hessian(derivative, 'canonical') - hessian.compute_hessian(derivative, 'non-canonical')
    assert np.max(np.abs(difference)) < 1e-12


def test_nuclear_second_derivative_by_hand():
    # -mu^n.F = -sum_A Z_A R_A.F, so d2/dR_A,a dF_b = -Z_A delta_ab; O first (Z = 8), then the two H (Z = 1).
    hessian = EnergyHessian(_parameters())
    expected = -np.array([[8, 0, 0], [0, 8, 0], [0, 0, 8],
                          [1, 0, 0], [0, 1, 0], [0, 0, 1],
                          [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    assert np.array_equal(hessian._nuclear_second_derivative('geom', 'F_el'), expected)
    assert np.array_equal(hessian._nuclear_second_derivative('F_el', 'geom'), expected.T)
    assert np.array_equal(hessian._nuclear_second_derivative('F_el', 'F_el'), np.zeros((3, 3)))
    assert np.array_equal(hessian._nuclear_second_derivative('geom', 'geom'),
                          hessian.H.molecule.nuclear_repulsion_energy_deriv2().np)


def test_reversed_order_is_the_transpose():
    # d2E/dF dR = d2E/dR dF, so swapping the two perturbations transposes the result; this pair runs the full tensor,
    # not the triangle.
    reversed_apt = EnergyDerivative(name='reversed LG APT', stepped_parameters=('F_el', 'geom'), sign=-1)
    hessian = EnergyHessian(_parameters())
    assert np.max(np.abs(hessian.compute_hessian(reversed_apt) - hessian.compute_hessian(LENGTH_GAUGE_APT).T)) < 1e-14


def test_polarizability_against_finite_difference():
    # The central difference has an error proportional to h^2, so (4 D(h) - D(2h)) / 3 removes it.
    parameters = _parameters()
    hessian = EnergyHessian(parameters)
    analytic = hessian.compute_hessian(POLARIZABILITY)
    h = 1e-3
    numeric = (4 * compute_energy_derivative(parameters, POLARIZABILITY, (h, h))
               - compute_energy_derivative(parameters, POLARIZABILITY, (2 * h, 2 * h))) / 3
    assert np.max(np.abs(analytic - numeric)) < 1e-6
    assert np.max(np.abs(hessian.compute_hessian(POLARIZABILITY, 'canonical') - analytic)) < 1e-10
    # A ground-state polarizability is positive definite: any field lowers the energy at second order.
    assert np.all(np.linalg.eigvalsh(analytic) > 0)


def test_raises():
    hessian = EnergyHessian(_parameters())
    with pytest.raises(ValueError, match="computes second derivatives"):
        hessian.compute_hessian(NUCLEAR_GRADIENT)
    with pytest.raises(NotImplementedError, match="not 'P_nuc'"):
        hessian.compute_hessian(MOMENTUM_HESSIAN)
    with pytest.raises(NotImplementedError, match="not 'P_nuc'"):
        hessian.compute_hessian(PHASE_SPACE_AAT)
    with pytest.raises(ValueError, match="orbitals must be"):
        hessian.compute_hessian(HESSIAN, orbitals='natural')
    with pytest.raises(ValueError, match="F_el is nonzero"):
        EnergyHessian(_parameters(F_el=[0.0, 0.0, 1e-3])).compute_hessian(HESSIAN)
