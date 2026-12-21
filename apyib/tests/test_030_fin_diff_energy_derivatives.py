import numpy as np
import psi4
import pytest
import apyib
from apyib.fin_diff import compute_energy_derivative
from apyib.perturbations import (EnergyDerivative, NUCLEAR_GRADIENT, MAGNETIC_FIELD_GRADIENT, HESSIAN,
                                 LENGTH_GAUGE_APT, MOMENTUM_HESSIAN, PHASE_SPACE_AAT)
from ..data.molecules import *

# The general finite-difference energy-derivative driver, fin_diff.compute_energy_derivative, and the displaced states.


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
    # Basis-free Gamma on a modest grid; P_nuc is absent, so the stepped momenta start from zero.
    parameters = _parameters('RHF')
    parameters.update({'ps_bf_partitioning_prefactor': 'charge',
                       'ps_bf_locality_factor(beta)': 9.0,
                       'ps_bf_partitioning_factor(sigma)': 2.0,
                       'spherical_grid_points': 302,
                       'radial_grid_points': 75,
                       'grid_pruning_scheme': 'none',
                       'magnetic_gauge_origin': magnetic_gauge_origin})
    return parameters


def _finite_difference(parameters):
    E_list, T_list, C, basis = apyib.energy.energy(parameters)
    return apyib.fin_diff.finite_difference(parameters, basis, C)


def _psi4_gradient(method):
    psi4.core.clean_options()
    psi4.set_options({'basis': 'STO-3G', 'scf_type': 'pk', 'mp2_type': 'conv', 'e_convergence': 1e-12,
                      'd_convergence': 1e-12})
    psi4.geometry(_parameters(method)['geom'])
    return psi4.gradient('scf' if method == 'RHF' else 'mp2').np.ravel()


@pytest.mark.parametrize('method', ['RHF', 'MP2'])
def test_nuclear_gradient(method):
    # Reference: Psi4's analytic gradient for the same energy (conventional integrals, as apyib uses).
    gradient_ref = _psi4_gradient(method)
    gradient = compute_energy_derivative(_parameters(method), NUCLEAR_GRADIENT, (0.0001,))
    assert np.max(np.abs(gradient_ref)) > 1e-2
    assert np.max(np.abs(gradient - gradient_ref)) < 1e-7


def test_displaced_states_gradient():
    # The phase-corrected displaced states carry the same energies, so their central difference is the gradient too.
    E, C, basis, T = _finite_difference(_parameters('MP2')).compute_displaced_states('geom', 0.0001)
    gradient = apyib.fin_diff.central_difference(E[0], E[1], 0.0001)
    assert np.max(np.abs(gradient - _psi4_gradient('MP2'))) < 1e-7
    # Nuclear displacements of a real calculation stay real: no complex arithmetic is introduced.
    assert E.dtype == np.float64
    nbf = 7
    assert [c.shape for c in C[0] + C[1]] == [(nbf, nbf)] * 18
    assert [b.nbf() for b in basis[0] + basis[1]] == [nbf] * 18


def test_displaced_states_magnetic_field():
    # In a magnetic field the Hamiltonian, and so the energy array, is complex. The Hamiltonian stays Hermitian, so
    # the SCF energy Tr[D(H + F)]/2 is real and its imaginary part must be rounding only. A closed-shell energy is even
    # in the field (time reversal), so the + and - steps give the same energy.
    E, C, basis, T = _finite_difference(_parameters('RHF')).compute_displaced_states('F_mag', 0.001)
    assert E.dtype == np.complex128
    assert E.shape == (2, 3)
    assert np.max(np.abs(E.imag)) < 1e-12
    assert np.max(np.abs(E[0] - E[1])) < 1e-10
    # The field must really enter: the displaced orbitals carry an imaginary part.
    assert all(c.dtype == np.complex128 for c in C[0] + C[1])
    assert min(np.max(np.abs(c.imag)) for c in C[0] + C[1]) > 1e-6


@pytest.mark.parametrize('method', ['RHF', 'CISD'])
def test_magnetic_field_gradient(method):
    # A closed-shell energy is even in the magnetic field (E(H) = E(-H) by time reversal), so dE/dH = 0 at H = 0.
    gradient = compute_energy_derivative(_parameters(method), MAGNETIC_FIELD_GRADIENT, (0.0001,))
    assert np.max(np.abs(gradient)) < 1e-8


# Regression references for the phase-space derivatives, recorded on 2026-12-18 from the code at commit 6a9dbca (before
# the phase-space Hamiltonian became a nuclear-momentum perturbation), basis-free Gamma with the parameters of
# _phase_space_parameters, steps 1e-2 (nuclear momentum) and 1e-3 (magnetic field). There is no independent route to
# these numbers in apyib, so they are not derived; they guard refactoring. The tolerances sit above the finite-difference
# noise floor, e_convergence / (4 h h): 2.5e-7 for the momentum Hessian (h = 1e-3) and 2.5e-8 for the AATs. Entries near
# 1e-9 are noise on elements that vanish by symmetry.
#
# The AAT references are linear in Gamma. They were re-signed on 2026-12-18 when the Theta p / Theta L transposes were
# removed (Gamma -> -Gamma, giving the sign of Tao et al. 2025, Eq. 33); recomputation gave exactly the negatives of the
# earlier recording. The momentum Hessian is even in Gamma and did not change.
momentum_Hessian_ref = np.array(
    [[ 3.419131644477602e-05,  3.552713678800501e-08,  2.131628207280301e-08, -7.105427357601002e-09,  0.000000000000000e+00,  7.105427357601002e-08, -1.421085471520200e-08, -7.105427357601002e-09, -1.421085471520200e-08],
     [ 3.552713678800501e-08,  3.423394900892163e-05, -7.105427357601002e-09, -7.105427357601002e-09,  4.263256414560601e-08,  3.552713678800501e-08,  7.105427357601002e-09,  1.421085471520200e-08,  3.552713678800501e-08],
     [ 2.131628207280301e-08, -7.105427357601002e-09,  3.416289473534562e-05,  1.421085471520200e-08,  1.421085471520200e-08, -2.131628207280301e-08,  6.394884621840902e-08, -2.131628207280301e-08, -7.105427357601002e-09],
     [-7.105427357601002e-09, -7.105427357601002e-09,  1.421085471520200e-08,  5.442402084554487e-04, -1.421085471520200e-08,  2.131628207280301e-08, -2.842170943040401e-08, -7.105427357601002e-09,  1.421085471520200e-08],
     [ 0.000000000000000e+00,  4.263256414560601e-08,  1.421085471520200e-08, -1.421085471520200e-08,  5.441975758913031e-04, -1.421085471520200e-08,  2.842170943040401e-08, -1.421085471520200e-08,  0.000000000000000e+00],
     [ 7.105427357601002e-08,  3.552713678800501e-08, -2.131628207280301e-08,  2.131628207280301e-08, -1.421085471520200e-08,  5.440057293526479e-04,  4.263256414560601e-08, -7.105427357601002e-09,  0.000000000000000e+00],
     [-1.421085471520200e-08,  7.105427357601002e-09,  6.394884621840902e-08, -2.842170943040401e-08,  2.842170943040401e-08,  4.263256414560601e-08,  5.442473138828063e-04, -2.842170943040401e-08, -1.421085471520200e-08],
     [-7.105427357601002e-09,  1.421085471520200e-08, -2.131628207280301e-08, -7.105427357601002e-09, -1.421085471520200e-08, -7.105427357601002e-09, -2.842170943040401e-08,  5.442046813186607e-04, -7.105427357601002e-09],
     [-1.421085471520200e-08,  3.552713678800501e-08, -7.105427357601002e-09,  1.421085471520200e-08,  0.000000000000000e+00,  0.000000000000000e+00, -1.421085471520200e-08, -7.105427357601002e-09,  5.440199402073631e-04]])

ps_AAT_ref = np.array(
    [[ 7.105427357601002e-10, -2.131628207280301e-09, -1.784812297955796e-05],
     [ 1.421085471520200e-09, -4.973799150320701e-09,  2.131628207280301e-09],
     [ 2.298392587363196e-05,  0.000000000000000e+00,  7.105427357601002e-10],
     [-7.105427357601002e-10,  1.421085471520200e-09,  8.384830607610638e-05],
     [-7.105427357601002e-10,  1.421085471520200e-09, -1.332608690063353e-04],
     [-2.489969119778834e-04,  2.351185912630172e-04, -2.842170943040401e-09],
     [ 0.000000000000000e+00,  4.263256414560601e-09,  8.384688499063486e-05],
     [ 2.131628207280301e-09, -4.263256414560601e-09,  1.332587373781280e-04],
     [-2.489947803496761e-04, -2.351164596348099e-04,  0.000000000000000e+00]])

ps_DO_AAT_ref = np.array(
    [[-2.131628207280301e-09, -2.131628207280301e-09, -1.307398633798584e-05],
     [ 2.842170943040401e-09, -4.973799150320701e-09,  1.421085471520200e-09],
     [ 2.368025775467686e-05,  0.000000000000000e+00,  1.421085471520200e-09],
     [ 7.105427357601002e-10,  0.000000000000000e+00,  8.029488185457012e-05],
     [-7.105427357601002e-10,  0.000000000000000e+00, -1.240550773218274e-04],
     [-1.879023159290227e-04,  1.470624511057395e-04, -4.973799150320701e-09],
     [ 0.000000000000000e+00,  0.000000000000000e+00,  8.029061859815556e-05],
     [-1.421085471520200e-09,  0.000000000000000e+00,  1.240607616637135e-04],
     [-1.879051580999658e-04, -1.470638721912110e-04, -2.131628207280301e-09]])


def test_momentum_Hessian():
    # Independent reference: the analytic phase-space momentum Hessian (ps_analytic_hessian). They agree to the
    # finite-difference noise floor (~2.5e-7; measured 1.3e-7 on 2026-12-18).
    W = compute_energy_derivative(_phase_space_parameters('common-origin'), MOMENTUM_HESSIAN, (0.001, 0.001))
    W_analytic = apyib.ps_analytic_hessian.analytic_derivative(
        _phase_space_parameters('common-origin')).compute_RHF_momentum_Hessian()
    assert np.max(np.abs(W_analytic)) > 1e-4
    assert np.max(np.abs(W - W_analytic)) < 1e-6
    assert np.max(np.abs(W - momentum_Hessian_ref)) < 1e-6


def _ps_AAT_nuclear_term(parameters):
    # d m^n_beta / dP_A alpha = Z_A/(2 M_A) eps[alpha, beta, gamma] R_A gamma (Duston et al. 2024, Eq. 58), from the
    # -m^n . B term of the nuclear energy; R from the common origin.
    molecule = psi4.geometry(parameters['geom'])
    R = np.array(molecule.geometry().np)
    Z = np.array([molecule.Z(A) for A in range(molecule.natom())])
    M = apyib.integrals.compute_nuclear_masses(molecule)
    return np.einsum('abg,l,lg->lab', apyib.perturbations.LEVI_CIVITA, Z / (2 * M), R).reshape(-1, 3)


def test_ps_AAT():
    # ps_AAT_ref is the electronic part (recorded before the -m^n . B term existed); the nuclear part is derived.
    parameters = _phase_space_parameters('common-origin')
    I = compute_energy_derivative(parameters, PHASE_SPACE_AAT, (0.01, 0.001))
    nuclear = _ps_AAT_nuclear_term(parameters)
    assert np.max(np.abs(nuclear)) > 1e-4
    assert np.max(np.abs(I - (ps_AAT_ref + nuclear))) < 1e-7


def test_ps_DO_AAT():
    # The distributed origin moves the magnetic gauge origin onto the atom whose momentum is stepped; it changes the
    # tensor (the two references differ by ~1e-4), so a run that silently kept the common origin would fail here. The
    # nuclear part is zero: atom A's moment is measured from atom A.
    I_DO = compute_energy_derivative(_phase_space_parameters('distributed-origin'), PHASE_SPACE_AAT, (0.01, 0.001),
                                     distributed_origin=True)
    assert np.max(np.abs(ps_DO_AAT_ref - ps_AAT_ref)) > 1e-5
    assert np.max(np.abs(I_DO - ps_DO_AAT_ref)) < 1e-7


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
    gradient = compute_energy_derivative(_parameters('RHF'), NUCLEAR_GRADIENT, (1e-3,))
    assert np.allclose(gradient, _b[0:9], rtol=0, atol=1e-10)
    gradient = compute_energy_derivative(_parameters('RHF'), MAGNETIC_FIELD_GRADIENT, (1e-3,))
    assert np.allclose(gradient, _b[12:15], rtol=0, atol=1e-10)


def test_second_derivative_stencil(quadratic_energy):
    # Same coordinate twice (the wide stencil on the diagonal) and two different quantities.
    hessian = compute_energy_derivative(_parameters('RHF'), HESSIAN, (1e-3, 1e-3))
    assert np.allclose(hessian, _block('geom', 9, 'geom', 9), rtol=0, atol=1e-8)
    # The APT is the dipole derivative, -d^2E/(dR dF).
    apt = compute_energy_derivative(_parameters('RHF'), LENGTH_GAUGE_APT, (1e-3, 2e-3))
    assert np.allclose(apt, -_block('geom', 9, 'F_el', 3), rtol=0, atol=1e-8)


def test_component_selection(quadratic_energy):
    block = compute_energy_derivative(_parameters('RHF'), LENGTH_GAUGE_APT, (1e-3, 1e-3), components=([7, 4], [2]))
    assert np.allclose(block, -_A[[7, 4]][:, [9 + 2]], rtol=0, atol=1e-8)


def test_phase_space_stencils(quadratic_energy):
    parameters = _phase_space_parameters('common-origin')
    W = compute_energy_derivative(parameters, MOMENTUM_HESSIAN, (1e-2, 1e-2))
    assert np.allclose(W, _block('P_nuc', 9, 'P_nuc', 9), rtol=0, atol=1e-8)
    I = compute_energy_derivative(parameters, PHASE_SPACE_AAT, (1e-2, 1e-3))
    assert np.allclose(I, -_block('P_nuc', 9, 'F_mag', 3), rtol=0, atol=1e-8)


def test_distributed_origin_rows(quadratic_energy):
    # Rows of atom A must be differentiated with the gauge origin on atom A, so they carry -R_A,x on top of the
    # common-origin result (see the gauge_origin term of _quadratic_energy).
    parameters = _phase_space_parameters('distributed-origin')
    R_x = np.repeat(psi4.geometry(parameters['geom']).geometry().np[:, 0], 3)
    assert np.max(np.abs(R_x)) > 1e-1
    expected = -_block('P_nuc', 9, 'F_mag', 3) - R_x[:, None]
    I_DO = compute_energy_derivative(parameters, PHASE_SPACE_AAT, (1e-2, 1e-3), distributed_origin=True)
    assert np.allclose(I_DO, expected, rtol=0, atol=1e-8)
    assert 'gauge_origin' not in parameters
    # Rows requested out of atom order come back in the requested order.
    rows = [8, 0, 4, 3]
    I_DO = compute_energy_derivative(parameters, PHASE_SPACE_AAT, (1e-2, 1e-3), components=(rows, None),
                                     distributed_origin=True)
    assert np.allclose(I_DO, expected[rows], rtol=0, atol=1e-8)


@pytest.mark.parametrize('parameters, derivative, message', [
    (_phase_space_parameters('common-origin'), PHASE_SPACE_AAT, 'magnetic_gauge_origin'),
    (_phase_space_parameters('distributed-origin'), MOMENTUM_HESSIAN, 'needs a magnetic field'),
    (_phase_space_parameters('distributed-origin'), EnergyDerivative('field-first', ('F_mag', 'P_nuc'), -1),
     'per-atom first parameter'),
])
def test_distributed_origin_raises(parameters, derivative, message):
    with pytest.raises(ValueError, match=message):
        compute_energy_derivative(parameters, derivative, (1e-2, 1e-3), distributed_origin=True)


def test_energy_derivative_raises():
    with pytest.raises(ValueError, match='needs 2 step sizes'):
        compute_energy_derivative(_parameters('RHF'), HESSIAN, (1e-3,))
    with pytest.raises(ValueError, match='components needs 2 entries'):
        compute_energy_derivative(_parameters('RHF'), HESSIAN, (1e-3, 1e-3), components=([0],))
    with pytest.raises(ValueError, match='cannot step'):
        EnergyDerivative('typo', ('geom', 'F_elec'), +1)
    with pytest.raises(ValueError, match='one or two'):
        EnergyDerivative('third', ('geom', 'geom', 'geom'), +1)
    with pytest.raises(ValueError, match='sign'):
        EnergyDerivative('half', ('geom',), 0.5)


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
])
def test_displace_raises(parameters, steps, message):
    with pytest.raises(ValueError, match=message):
        apyib.fin_diff.displace(parameters, steps)
