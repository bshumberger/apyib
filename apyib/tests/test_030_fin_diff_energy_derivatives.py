import numpy as np
import psi4
import pytest
import apyib
from ..data.molecules import *

# Finite-difference energy derivatives that had no tests before the finite-difference solver was generalized.


def _parameters(method):
    return {'geom': moldict["H2O"],
            'basis': 'STO-3G',
            'method': method,
            'e_convergence': 1e-12,
            'd_convergence': 1e-12,
            'DIIS': True,
            'freeze_core': False,
            'F_el': [0.0, 0.0, 0.0],
            'F_mag': [0.0, 0.0, 0.0],
            'max_iterations': 120}


def _phase_space_parameters(magnetic_gauge_origin):
    parameters = _parameters('RHF')
    parameters.update({'hamiltonian': 'phase-space',
                       'ps_formulation': 'atomic-orbital',
                       'ps_ao_locality_factor(w)': 0.3,
                       'magnetic_gauge_origin': magnetic_gauge_origin})
    return parameters


def _finite_difference(parameters):
    E_list, T_list, C, basis = apyib.energy.energy(parameters)
    return apyib.fin_diff.finite_difference(parameters, basis, C)


@pytest.mark.parametrize('method', ['RHF', 'MP2'])
def test_nuclear_gradient(method):
    # Reference: Psi4's analytic gradient for the same energy (conventional integrals, as apyib uses).
    parameters = _parameters(method)
    psi4.core.clean_options()
    psi4.set_options({'basis': 'STO-3G', 'scf_type': 'pk', 'mp2_type': 'conv', 'e_convergence': 1e-12,
                      'd_convergence': 1e-12})
    psi4.geometry(parameters['geom'])
    gradient_ref = psi4.gradient('scf' if method == 'RHF' else 'mp2').np

    gradient, nuc_pos_C, nuc_neg_C, nuc_pos_basis, nuc_neg_basis, nuc_pos_T, nuc_neg_T = \
        _finite_difference(parameters).compute_Nuclear_Gradient(0.0001)
    assert np.max(np.abs(gradient_ref)) > 1e-2
    assert np.max(np.abs(gradient - gradient_ref)) < 1e-7
    assert len(nuc_pos_C) == len(nuc_neg_T) == 9


@pytest.mark.parametrize('method', ['RHF', 'CISD'])
def test_magnetic_field_gradient(method):
    # A closed-shell energy is even in the magnetic field (E(H) = E(-H) by time reversal), so dE/dH = 0 at H = 0.
    gradient, mag_pos_C, mag_neg_C, mag_pos_basis, mag_neg_basis, mag_pos_T, mag_neg_T = \
        _finite_difference(_parameters(method)).compute_Magnetic_Field_Gradient(0.0001)
    assert np.max(np.abs(gradient)) < 1e-8
    assert len(mag_pos_C) == len(mag_neg_T) == 3


def test_momentum_Hessian():
    # Reference: the analytic phase-space momentum Hessian (ps_analytic_hessian), an independent route.
    W_ref = apyib.ps_analytic_hessian.analytic_derivative(_phase_space_parameters('common-origin')).compute_RHF_momentum_Hessian()
    W = _finite_difference(_phase_space_parameters('common-origin')).compute_momentum_Hessian(0.001)
    assert np.max(np.abs(W_ref)) > 1e-4
    assert np.max(np.abs(W - W_ref)) < 2e-7


# Regression references, recorded from the code at commit fb130cd (2026-12-18) with steps 1e-3 (magnetic field) and
# 1e-2 (nuclear momentum). There is no independent route to these phase-space AATs in apyib, so they are not derived;
# they guard the generalization of the finite-difference solver. Entries near 1e-9 are finite-difference noise on
# elements that vanish by symmetry, which sets the 1e-8 tolerance.
ps_AAT_ref = np.array(
    [[ 0.000000000000e+00,  7.105427357601e-10, -1.477431510466e-05],
     [ 2.842170943040e-09, -7.105427357601e-10, -2.131628207280e-09],
     [ 2.298463641637e-05,  2.131628207280e-09,  2.131628207280e-09],
     [-1.421085471520e-09, -7.105427357601e-10,  5.942126790615e-05],
     [ 1.421085471520e-09, -2.842170943040e-09, -1.523645210000e-04],
     [-2.491226780421e-04,  2.351690397973e-04, -1.421085471520e-09],
     [-1.421085471520e-09, -2.131628207280e-09,  5.942482061982e-05],
     [-4.973799150321e-09,  2.131628207280e-09,  1.523666526282e-04],
     [-2.491219674994e-04, -2.351711714255e-04,  2.842170943040e-09]])

ps_DO_AAT_ref = np.array(
    [[ 7.105427357601e-10,  7.105427357601e-10, -1.045705744218e-05],
     [ 1.421085471520e-09, -7.105427357601e-10, -1.421085471520e-09],
     [ 2.369588969486e-05,  2.131628207280e-09, -1.421085471520e-09],
     [-2.842170943040e-09, -7.105427357601e-10,  9.726903726914e-05],
     [-1.421085471520e-09, -2.131628207280e-09, -1.894925105717e-04],
     [-1.880131605958e-04,  1.470901622724e-04, -2.842170943040e-09],
     [-7.105427357601e-10, -7.105427357601e-10,  9.726903726914e-05],
     [ 1.421085471520e-09, -4.263256414561e-09,  1.894903789434e-04],
     [-1.880138711385e-04, -1.470922939006e-04, -2.131628207280e-09]])


def test_ps_AAT():
    I = _finite_difference(_phase_space_parameters('common-origin')).compute_ps_AAT(0.001, 0.01)
    assert np.max(np.abs(I - ps_AAT_ref)) < 1e-8


def test_ps_DO_AAT():
    # The distributed origin moves the magnetic gauge origin onto the atom whose momentum is stepped; it changes the
    # tensor (the two references differ by ~1e-4), so a run that silently kept the common origin would fail here.
    I_DO = _finite_difference(_phase_space_parameters('distributed-origin')).compute_ps_DO_AAT(0.001, 0.01)
    assert np.max(np.abs(ps_DO_AAT_ref - ps_AAT_ref)) > 1e-5
    assert np.max(np.abs(I_DO - ps_DO_AAT_ref)) < 1e-8


# ----------------------------------------------------------------------------------------------------------------------
# Stencil tests. The energy is replaced by a known quadratic in every stepped quantity,
#     E(x) = b.x + 1/2 x.A.x,
# so the derivatives are known exactly: dE/dx_a = b_a and d^2E/(dx_a dx_b) = A_ab. Central differences are exact for a
# quadratic (the step-size error starts at the third derivative), on and off the diagonal, so only rounding remains.
# For H2O, x holds the 9 nuclear position components, then F_el, F_mag (3 each), then the 9 nuclear momentum
# components.
# ----------------------------------------------------------------------------------------------------------------------

_OFFSET = {'geom': 0, 'F_el': 9, 'F_mag': 12, 'P_nuc': 15}
_b = np.arange(1.0, 25.0)
_A = np.add.outer(np.arange(24.0), 2.0 * np.arange(24.0)) % 7 - 3.0
_A = _A + _A.T


def _quadratic_energy(parameters, steps, print_level=0):
    x = np.zeros(24)
    for key, component, step in steps:
        x[_OFFSET[key] + component] += step
    # A gauge-origin dependence for the distributed-origin test: the P_nuc x F_mag block gains gauge_origin[0].
    gauge_origin = parameters.get('gauge_origin') or [0.0, 0.0, 0.0]
    E = _b @ x + 0.5 * x @ _A @ x
    return E + gauge_origin[0] * np.sum(x[15:24]) * np.sum(x[12:15])


@pytest.fixture
def quadratic_energy(monkeypatch):
    monkeypatch.setattr(apyib.fin_diff, '_displaced_energy', _quadratic_energy)


def _block(first_key, n_first, second_key, n_second):
    return _A[_OFFSET[first_key]:_OFFSET[first_key] + n_first, _OFFSET[second_key]:_OFFSET[second_key] + n_second]


def test_first_derivative_stencil(quadratic_energy):
    gradient = apyib.fin_diff.compute_energy_derivative(_parameters('RHF'), 'geom', 1e-3)
    assert np.allclose(gradient, _b[0:9], rtol=0, atol=1e-10)
    gradient = apyib.fin_diff.compute_energy_derivative(_parameters('RHF'), 'F_mag', 1e-3)
    assert np.allclose(gradient, _b[12:15], rtol=0, atol=1e-10)


def test_second_derivative_stencil(quadratic_energy):
    fd = apyib.fin_diff.finite_difference(_parameters('RHF'), None, None)
    # Same coordinate twice (the wide stencil on the diagonal) and two different quantities.
    assert np.allclose(fd.compute_Hessian(1e-3), _block('geom', 9, 'geom', 9), rtol=0, atol=1e-8)
    # The APT is the dipole derivative, -d^2E/(dR dF).
    assert np.allclose(fd.compute_APT(1e-3, 2e-3), -_block('geom', 9, 'F_el', 3), rtol=0, atol=1e-8)


def test_component_selection(quadratic_energy):
    block = apyib.fin_diff.compute_energy_derivative(_parameters('RHF'), 'geom', 1e-3, 'F_el', 1e-3,
                                                    first_components=[4, 7], second_components=[2])
    assert np.allclose(block, _A[[4, 7]][:, [9 + 2]], rtol=0, atol=1e-8)


def test_phase_space_stencils(quadratic_energy):
    fd = apyib.fin_diff.finite_difference(_phase_space_parameters('common-origin'), None, None)
    assert np.allclose(fd.compute_momentum_Hessian(1e-2), _block('P_nuc', 9, 'P_nuc', 9), rtol=0, atol=1e-8)
    assert np.allclose(fd.compute_ps_AAT(1e-3, 1e-2), -_block('P_nuc', 9, 'F_mag', 3), rtol=0, atol=1e-8)


def test_distributed_origin_rows(quadratic_energy):
    # Rows of atom A must be differentiated with the gauge origin on atom A, so they carry -R_A,x on top of the
    # common-origin result (see the gauge_origin term of _quadratic_energy).
    parameters = _phase_space_parameters('distributed-origin')
    fd = apyib.fin_diff.finite_difference(parameters, None, None)
    R_x = np.repeat(psi4.geometry(parameters['geom']).geometry().np[:, 0], 3)
    assert np.max(np.abs(R_x)) > 1e-1
    expected = -_block('P_nuc', 9, 'F_mag', 3) - R_x[:, None]
    assert np.allclose(fd.compute_ps_DO_AAT(1e-3, 1e-2), expected, rtol=0, atol=1e-8)
    assert 'gauge_origin' not in parameters


def test_displace():
    parameters = _phase_space_parameters('common-origin')
    reference = psi4.geometry(parameters['geom']).geometry().np.copy()
    displaced = apyib.fin_diff.displace(parameters, [('geom', 4, 0.1), ('geom', 4, 0.2), ('geom', 0, -0.3),
                                                     ('F_el', 2, 0.5), ('P_nuc', 8, 0.25)])
    expected_geom = reference.copy()
    expected_geom[1, 1] += 0.1 + 0.2
    expected_geom[0, 0] -= 0.3
    assert np.allclose(psi4.geometry(displaced['geom']).geometry().np, expected_geom, rtol=0, atol=1e-10)
    assert displaced['F_el'] == [0.0, 0.0, 0.5]
    assert displaced['P_nuc'] == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.25]]
    # The reference parameters are untouched.
    assert parameters == _phase_space_parameters('common-origin')


@pytest.mark.parametrize('parameters, steps, message', [
    (_parameters('RHF'), [('F_elec', 0, 0.1)], 'Cannot step'),
    (_parameters('RHF'), [('F_el', 3, 0.1)], 'out of range'),
    (_parameters('RHF'), [('geom', 9, 0.1)], 'out of range'),
    (_parameters('RHF'), [('P_nuc', 0, 0.1)], 'phase-space'),
])
def test_displace_raises(parameters, steps, message):
    with pytest.raises(ValueError, match=message):
        apyib.fin_diff.displace(parameters, steps)
