"""Contains tests of the analytic RHF energy second derivatives."""

import numpy as np
import pytest

from apyib.analytic_hessian import EnergyHessian
from apyib.fin_diff import compute_energy_derivative
from apyib.integrals import compute_nuclear_masses
from apyib.perturbations import (EnergyDerivative, HESSIAN, LENGTH_GAUGE_APT, LEVI_CIVITA, MOMENTUM_HESSIAN,
                                 NUCLEAR_GRADIENT, PHASE_SPACE_AAT)
from .test_030_fin_diff_energy_derivatives import _ps_AAT_nuclear_term, momentum_Hessian_ref, ps_AAT_ref
from ..data.molecules import moldict

POLARIZABILITY = EnergyDerivative(name='polarizability', stepped_parameters=('F_el', 'F_el'), sign=-1)
MAGNETIC_HESSIAN = EnergyDerivative(name='magnetic Hessian', stepped_parameters=('F_mag', 'F_mag'), sign=+1)
VECTOR_POTENTIAL_HESSIAN = EnergyDerivative(name='vector potential Hessian', stepped_parameters=('F_mom', 'F_mom'),
                                            sign=+1)
MAGNETIC_VECTOR_POTENTIAL = EnergyDerivative(name='magnetic field and vector potential',
                                             stepped_parameters=('F_mag', 'F_mom'), sign=+1)
MOMENTUM_VECTOR_POTENTIAL = EnergyDerivative(name='nuclear momentum and vector potential',
                                             stepped_parameters=('P_nuc', 'F_mom'), sign=+1)


def _parameters(freeze_core=False, **changes):
    parameters = {'geom': moldict['H2O'], 'basis': 'STO-3G', 'method': 'RHF', 'e_convergence': 1e-13,
                  'd_convergence': 1e-13, 'DIIS': True, 'freeze_core': freeze_core, 'F_el': [0.0, 0.0, 0.0],
                  'F_mag': [0.0, 0.0, 0.0], 'F_mom': [0.0, 0.0, 0.0], 'max_iterations': 200}
    parameters.update(changes)
    return parameters


def _phase_space_parameters(freeze_core=False, **changes):
    # The basis-free Gamma and grid of test_030, whose recorded finite-difference values the tests below compare with.
    parameters = _parameters(freeze_core, e_convergence=1e-12, d_convergence=1e-12, max_iterations=120,
                             **{'ps_bf_partitioning_prefactor': 'charge', 'ps_bf_locality_factor(beta)': 9.0,
                                'ps_bf_partitioning_factor(sigma)': 2.0, 'spherical_grid_points': 302,
                                'radial_grid_points': 75, 'grid_pruning_scheme': 'none',
                                'magnetic_gauge_origin': 'common-origin'})
    parameters.update(changes)
    return parameters


def _general_second_derivative(o, eps, ERI, U_x, U_y, F_x, F_y, S_x, S_y, h_xy, S_xy, ERI_xy):
    # The general second derivative in complex arithmetic, for canonical reference orbitals, written term by term with
    # the bra-side U* and ket-side U kept separate; it assumes nothing about whether the perturbations are real or
    # imaginary. ERI[p, q, r, s] = <pq|rs>, real; U, F, S complex (nbf, nbf).
    e_o = eps[o]
    d2E = 2 * np.trace(h_xy) + np.einsum('ijij->', 2 * ERI_xy - ERI_xy.swapaxes(2, 3)) - 2 * np.sum(e_o * np.diag(S_xy))
    UU = U_x[:, o].conj() * U_y[:, o] + U_y[:, o].conj() * U_x[:, o]
    d2E += -2 * np.sum(e_o[None, :] * UU) + 2 * np.sum(eps[:, None] * UU)
    d2E += -2 * np.sum(e_o[None, :] * (U_x[:, o].conj() * S_y[:, o] + U_y[:, o].conj() * S_x[:, o]
                                      + U_x[:, o] * S_y[o, :].T + U_y[:, o] * S_x[o, :].T))
    d2E += 2 * np.sum(U_x[:, o].conj() * F_y[:, o] + U_x[:, o] * F_y[o, :].T
                      + U_y[:, o].conj() * F_x[:, o] + U_y[:, o] * F_x[o, :].T)
    g = ERI
    d2E += 2 * (np.einsum('pi,qj,pqij->', U_x[:, o].conj(), U_y[:, o].conj(), 2 * g[:, :, o, o] - g[:, :, o, o].swapaxes(2, 3))
                + np.einsum('pi,qj,ijpq->', U_x[:, o], U_y[:, o], 2 * g[o, o] - g[o, o].swapaxes(0, 1))
                + np.einsum('pi,qj,pjiq->', U_x[:, o].conj(), U_y[:, o], 2 * g[:, o, o, :] - g[:, o, :, o].swapaxes(2, 3))
                + np.einsum('pi,qj,pjiq->', U_y[:, o].conj(), U_x[:, o], 2 * g[:, o, o, :] - g[:, o, :, o].swapaxes(2, 3)))
    return d2E


def _random_integrals(rng, nbf):
    # Real <pq|rs> with the symmetries of real orbitals: <pq|rs> = <qp|sr> = <rs|pq> = <rq|ps>.
    g = rng.normal(size=(nbf,) * 4)
    g = g + g.transpose(1, 0, 3, 2)
    g = g + g.transpose(2, 3, 0, 1)
    g = g + g.transpose(2, 1, 0, 3)
    return g + g.transpose(0, 3, 2, 1)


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


@pytest.mark.parametrize('imaginary', [False, True])
def test_element_matches_the_general_formula(imaginary):
    # The element routine, built on eta and the orbital Hessian A, against the general formula written term by term in
    # complex arithmetic, for random basis-dependent responses. The imaginary case is the GIAO form, which no Psi4 integral
    # reaches yet: Im S antisymmetric, Im U_pq = Im U_qp - Im S_pq. The real case: S symmetric, U_pq = -U_qp - S_pq.
    rng = np.random.default_rng(7)
    nbf, no = 7, 3
    o = slice(0, no)
    eps = np.sort(rng.normal(size=nbf))
    g = _random_integrals(rng, nbf)

    def response(S):
        A = rng.normal(size=(nbf, nbf))
        U = (A + A.T) - S / 2 if imaginary else (A - A.T) / 2 - S / 2
        assert np.allclose(U, U.T - S) if imaginary else np.allclose(U, -U.T - S)
        return U

    def skeleton():
        A = rng.normal(size=(nbf, nbf))
        return A - A.T if imaginary else A + A.T

    S_x, S_y, F_x, F_y = skeleton(), skeleton(), skeleton(), skeleton()
    U_x, U_y = response(S_x), response(S_y)
    h_xy, S_xy = rng.normal(size=(no, no)), rng.normal(size=(no, no))
    h_xy, S_xy = h_xy + h_xy.T, S_xy + S_xy.T
    ERI_xy = _random_integrals(rng, no)
    # A in its real-orbital form, built independently of the module's: A'' = <pq|ji> - <pj|qi>,
    # A' = 4<pq|ij> - <pq|ji> - <pj|qi>.
    if imaginary:
        A = g[:, :, o, o].swapaxes(2, 3) - g[:, o, :, o].transpose(0, 2, 3, 1)
    else:
        A = 4 * g[:, :, o, o] - g[:, :, o, o].swapaxes(2, 3) - g[:, o, :, o].transpose(0, 2, 3, 1)
    A_U_y = np.einsum('qj,pqij->pi', U_y[:, o], A)
    element = EnergyHessian._second_derivative_element(o, eps, U_x, U_y, F_x, F_y, S_x, S_y, A_U_y, h_xy, S_xy,
                                                       ERI_xy)
    phase = 1j if imaginary else 1
    expected = _general_second_derivative(o, eps, g, phase * U_x, phase * U_y, phase * F_x, phase * F_y, phase * S_x,
                                          phase * S_y, h_xy, S_xy, ERI_xy)
    assert abs(expected.imag) < 1e-10
    assert abs(element - expected.real) < 1e-10 * abs(expected.real)


def test_phase_space_AAT_against_finite_difference():
    # ps_AAT_ref is test_030's finite-difference electronic part; the nuclear part there is derived by hand.
    parameters = _phase_space_parameters()
    analytic = EnergyHessian(parameters).compute_hessian(PHASE_SPACE_AAT)
    assert np.max(np.abs(analytic)) > 1e-4
    assert np.max(np.abs(analytic - (ps_AAT_ref + _ps_AAT_nuclear_term(parameters)))) < 1e-7


def test_momentum_Hessian_against_finite_difference():
    # momentum_Hessian_ref is test_030's finite difference (step 1e-3, noise ~2.5e-7). It is dominated by the nuclear
    # kinetic energy, 1/M; the electronic part is checked separately below.
    analytic = EnergyHessian(_phase_space_parameters()).compute_hessian(MOMENTUM_HESSIAN)
    assert np.max(np.abs(analytic - momentum_Hessian_ref)) < 5e-7


def test_phase_space_AAT_from_a_shifted_gauge_origin():
    # The magnetic operator and -m^n.B are both measured from R_O; a finite difference of the same Hamiltonian checks
    # that the analytic electronic and nuclear parts follow it. One hydrogen's rows keep the run short.
    R_O = [0.3, -0.4, 0.5]
    parameters = _phase_space_parameters(magnetic_gauge_origin='distributed-origin', gauge_origin=R_O)
    rows = [3, 4, 5]
    analytic = EnergyHessian(parameters).compute_hessian(PHASE_SPACE_AAT)[rows]
    finite_difference = compute_energy_derivative(parameters, PHASE_SPACE_AAT, (0.01, 0.001), components=(rows, None),
                                                  num_processes=4)
    common_origin = EnergyHessian(_phase_space_parameters()).compute_hessian(PHASE_SPACE_AAT)[rows]
    assert np.max(np.abs(analytic - common_origin)) > 1e-5
    assert np.max(np.abs(analytic - finite_difference)) < 1e-7


def test_momentum_Hessian_electronic_part_against_finite_difference():
    # The electronic part (~1e-7) is below the noise of the step-1e-3 difference above. The Hamiltonian is linear in P
    # (the Gamma^2 term is omitted), so the energy is close to quadratic in P and a large step adds little truncation
    # error while dividing the rounding noise by step^2. One hydrogen's rows keep the run short.
    parameters = _phase_space_parameters(e_convergence=1e-13, d_convergence=1e-13)
    hessian = EnergyHessian(parameters)
    nuclear = hessian._nuclear_second_derivative('P_nuc', 'P_nuc')
    rows = [3, 4, 5]
    electronic = (hessian.compute_hessian(MOMENTUM_HESSIAN) - nuclear)[rows]
    finite_difference = np.asarray(compute_energy_derivative(parameters, MOMENTUM_HESSIAN, (0.2, 0.2),
                                                             components=(rows, None), num_processes=4)) - nuclear[rows]
    assert np.max(np.abs(electronic)) > 1e-7
    assert np.max(np.abs(finite_difference - electronic)) < 1e-10


@pytest.mark.parametrize('derivative', [MOMENTUM_HESSIAN, PHASE_SPACE_AAT])
def test_phase_space_orbital_choice_and_frozen_core(derivative):
    reference = EnergyHessian(_phase_space_parameters()).compute_hessian(derivative)
    canonical = EnergyHessian(_phase_space_parameters()).compute_hessian(derivative, 'canonical')
    frozen = EnergyHessian(_phase_space_parameters(freeze_core=True)).compute_hessian(derivative)
    assert np.max(np.abs(canonical - reference)) < 1e-12
    assert np.max(np.abs(frozen - reference)) < 1e-12


def test_phase_space_nuclear_terms_by_hand():
    # P^2/2M gives delta_AB delta_ab / M_A; -m^n.B with m^n = sum_A Z_A/(2 M_A) (R_A - R_O) x P_A gives
    # d2/dP_A,a dH_b = -Z_A/(2 M_A) eps[a, b, g] (R_A - R_O)_g, here from a gauge origin away from the coordinate origin.
    R_O = np.array([0.1, -0.2, 0.3])
    hessian = EnergyHessian(_parameters(magnetic_gauge_origin='distributed-origin', gauge_origin=R_O))
    molecule = hessian.H.molecule
    M = compute_nuclear_masses(molecule)
    R = np.array(molecule.geometry().np)
    Z = np.array([8.0, 1.0, 1.0])
    expected_PP = np.zeros((9, 9))
    expected_PH = np.zeros((9, 3))
    for A in range(3):
        for a in range(3):
            expected_PP[3 * A + a, 3 * A + a] = 1 / M[A]
            for b in range(3):
                expected_PH[3 * A + a, b] = -sum(Z[A] / (2 * M[A]) * LEVI_CIVITA[a, b, g] * (R[A, g] - R_O[g])
                                                 for g in range(3))
    assert np.max(np.abs(hessian._nuclear_second_derivative('P_nuc', 'P_nuc') - expected_PP)) < 1e-15
    assert np.max(np.abs(hessian._nuclear_second_derivative('P_nuc', 'F_mag') - expected_PH)) < 1e-15
    assert np.max(np.abs(hessian._nuclear_second_derivative('F_mag', 'P_nuc') - expected_PH.T)) < 1e-15
    assert np.max(np.abs(expected_PH)) > 1e-5


@pytest.mark.parametrize('pair', [('geom', 'F_mag'), ('F_el', 'F_mag'), ('geom', 'F_mom'), ('F_mom', 'F_el'),
                                  ('geom', 'P_nuc'), ('P_nuc', 'F_el')])
def test_real_and_imaginary_pairs_are_zero(pair):
    # Real x imaginary: the electronic part vanishes, and at zero field and momentum so does the nuclear part.
    derivative = EnergyDerivative(name='real and imaginary', stepped_parameters=pair, sign=+1)
    result = EnergyHessian(_phase_space_parameters()).compute_hessian(derivative)
    sizes = tuple(9 if key in ('geom', 'P_nuc') else 3 for key in pair)
    assert result.shape == sizes
    assert np.array_equal(result, np.zeros(sizes))


def test_real_and_imaginary_electronic_terms_cancel():
    # The shortcut above rests on the term-by-term cancellation of the general formula; here it is evaluated
    # with the code's own responses for a nuclear displacement (basis dependent) and a magnetic field. The skeleton
    # second derivatives on the diagonal vanish for any orbitals (imaginary derivatives of real quantities), so they
    # are set to zero.
    hessian = EnergyHessian(_parameters())
    mo_basis_bundle = hessian._setup_mo_basis()
    o, eps = mo_basis_bundle.o, hessian.wfn.eps
    nuclear = hessian._first_order_response(mo_basis_bundle, 'geom', 'non-canonical')
    magnetic = hessian._first_order_response(mo_basis_bundle, 'F_mag', 'non-canonical')
    zero_h, zero_ERI = np.zeros((mo_basis_bundle.no, mo_basis_bundle.no)), np.zeros((mo_basis_bundle.no,) * 4)
    largest_term = 0.0
    for x in range(9):
        for y in range(3):
            d2E = _general_second_derivative(o, eps, mo_basis_bundle.ERI, nuclear.U[x], 1j * magnetic.U[y],
                                             nuclear.F[x], 1j * magnetic.F[y], nuclear.S[x],
                                             np.zeros_like(nuclear.S[x]), zero_h, zero_h, zero_ERI)
            assert abs(d2E) < 1e-12
            largest_term = max(largest_term, np.max(np.abs(nuclear.U[x][:, o] * magnetic.F[y][:, o])))
    assert largest_term > 1e-3


def test_raises():
    hessian = EnergyHessian(_parameters())
    with pytest.raises(ValueError, match="computes second derivatives"):
        hessian.compute_hessian(NUCLEAR_GRADIENT)
    with pytest.raises(ValueError, match="orbitals must be"):
        hessian.compute_hessian(HESSIAN, orbitals='natural')
    with pytest.raises(ValueError, match="F_el is nonzero"):
        EnergyHessian(_parameters(F_el=[0.0, 0.0, 1e-3])).compute_hessian(HESSIAN)
    with pytest.raises(ValueError, match="P_nuc is nonzero"):
        EnergyHessian(_phase_space_parameters(P_nuc=[[1e-3, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])).compute_hessian(MOMENTUM_HESSIAN)
    for derivative, omitted in [(MAGNETIC_HESSIAN, r"\(1/8\)\|H x r\|\^2"), (VECTOR_POTENTIAL_HESSIAN, r"\(1/2\)\|A\|\^2"),
                                (MAGNETIC_VECTOR_POTENTIAL, "cross term"), (MOMENTUM_VECTOR_POTENTIAL, "coupling of Gamma")]:
        with pytest.raises(NotImplementedError, match=omitted):
            hessian.compute_hessian(derivative)
    with pytest.raises(NotImplementedError, match="GIAOs"):
        EnergyHessian(_parameters(magnetic_gauge_origin='GIAO')).compute_hessian(PHASE_SPACE_AAT)
