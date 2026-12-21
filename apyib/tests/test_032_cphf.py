import dataclasses
from types import SimpleNamespace
import numpy as np
import opt_einsum as oe
import psi4
import pytest
import apyib
from apyib.perturbations import ORBITAL_RESPONSE, PERTURBED_PARAMETERS
from ..data.molecules import *

# The general CPHF solver against the master equation it solves
# (~/Documents/Notes/general_hessian/general_hessian_theory.tex, eq:cphf_general):
#
#   sum_bj G_abij U_bj + sum_bj (2<ab|ij> - <ab|ji>) U*_bj = B_ai,
#   G_abij = (eps_a - eps_i) delta_ab delta_ij + 2<aj|ib> - <aj|bi>,
#   B_ai = -F^alpha_ai + S^alpha_ai eps_i + sum_jk S^alpha_jk (2<ak|ij> - <ak|ji>),
#
# with orthonormality U*_pq + U_qp + S^alpha_pq = 0. The residuals here are written from that equation in complex
# arithmetic, sharing no algebra with the solver's real/imaginary split.


def _parameters(freeze_core):
    return {'geom': moldict["H2O"],
            'basis': 'STO-3G',
            'method': 'RHF',
            'e_convergence': 1e-12,
            'd_convergence': 1e-12,
            'DIIS': True,
            'freeze_core': freeze_core,
            'F_el': [0.0, 0.0, 0.0],
            'F_mag': [0.0, 0.0, 0.0],
            'max_iterations': 120}


@pytest.fixture(scope='module', params=[False, True], ids=['all-electron', 'frozen-core'])
def reference(request):
    psi4.core.be_quiet()
    derivative = apyib.analytic_base.AnalyticDerivative(_parameters(request.param))
    return derivative, derivative._setup_mo_basis()


def _nuclear_derivatives(m):
    """Skeleton Fock and overlap derivatives for every nuclear displacement, as dH/dR enters the CPHF equations."""
    F_alpha, S_alpha = [], []
    for atom in range(m.natom):
        T = m.mints.mo_oei_deriv1('KINETIC', atom, m.C_p4, m.C_p4)
        V = m.mints.mo_oei_deriv1('POTENTIAL', atom, m.C_p4, m.C_p4)
        S = m.mints.mo_oei_deriv1('OVERLAP', atom, m.C_p4, m.C_p4)
        ERI = m.mints.mo_tei_deriv1(atom, m.C_p4, m.C_p4, m.C_p4, m.C_p4)
        for a in range(3):
            g = ERI[a].np.swapaxes(1, 2)  # <pq|rs>
            # F^alpha_pq = h^alpha_pq + sum_i (2<pi|qi>^alpha - <pi|iq>^alpha)
            F_alpha.append(T[a].np + V[a].np + 2 * oe.contract('piqi->pq', g[:, m.o, :, m.o])
                           - oe.contract('piiq->pq', g[:, m.o, m.o, :]))
            S_alpha.append(S[a].np)
    return np.array(F_alpha), np.array(S_alpha)


def _magnetic_derivatives(m):
    """Im dH/dB = +L/2 in the MO basis: hamiltonian.py adds -B . mu_mag with mu_mag = -(i/2) L."""
    L = m.mints.ao_angular_momentum()
    return np.array([oe.contract('mp,mn,nq->pq', m.C, 0.5 * L[a].np, m.C) for a in range(3)])


def _master_equation_residual(derivative, m, U, F_alpha, S_alpha):
    """B_ai minus the left-hand side of eq:cphf_general, for complex U and F^alpha."""
    o, v, g = m.o, m.v, m.ERI
    eps = derivative.wfn.eps
    G = 2 * g[v, o, o, v].transpose(0, 2, 3, 1) - g[v, o, v, o].transpose(0, 3, 2, 1)  # 2<aj|ib> - <aj|bi>
    K = 2 * g[v, v, o, o] - g[v, v, o, o].transpose(0, 1, 3, 2)                       # 2<ab|ij> - <ab|ji>
    lhs = ((eps[v].reshape(-1, 1) - eps[o]) * U[v, o]
           + oe.contract('aibj,bj->ai', G, U[v, o])
           + oe.contract('abij,bj->ai', K, np.conjugate(U[v, o])))
    B = -F_alpha[v, o] + S_alpha[v, o] * eps[o] + oe.contract(
        'jk,akij->ai', S_alpha[o, o], 2 * g[v, o, o, o] - g[v, o, o, o].transpose(0, 1, 3, 2))
    return B - lhs


def _fock_derivative(derivative, m, U, F_alpha):
    """Total derivative of the MO Fock matrix for complex U, phi'_p = sum_r U_rp phi_r, about canonical orbitals.

    dF_pq = F^alpha_pq + U*_qp eps_q + U_pq eps_p
            + sum_rk [U*_rk (2<pr|qk> - <pr|kq>) + U_rk (2<pk|qr> - <pk|rq>)],  k occupied.
    """
    o, g = m.o, m.ERI
    eps = derivative.wfn.eps
    return (F_alpha + np.conjugate(U).T * eps + U * eps.reshape(-1, 1)
            + oe.contract('rk,prqk->pq', np.conjugate(U[:, o]), 2 * g[:, :, :, o] - g[:, :, o, :].swapaxes(2, 3))
            + oe.contract('rk,pkqr->pq', U[:, o], 2 * g[:, o, :, :] - g[:, o, :, :].swapaxes(2, 3)))


def _off_diagonal_pairs(m, orbitals):
    """The occupied-occupied and virtual-virtual pairs whose Fock element the CPHF keeps at zero."""
    nbf = m.nbf
    mask = np.zeros((nbf, nbf), dtype=bool)
    if orbitals == 'canonical':
        mask[m.o, m.o] = mask[m.v, m.v] = True
        mask[np.diag_indices(nbf)] = False
    else:
        # Non-canonical with frozen core: only the frozen-active rotations are determined.
        mask[m.f_, m.o_] = mask[m.o_, m.f_] = True
    return mask


def test_orbital_response_table():
    # Every parameter a finite difference can step has a CPHF description, and only those.
    assert set(ORBITAL_RESPONSE) == set(PERTURBED_PARAMETERS)
    # Real: nuclear position and electric field. Imaginary (dH/d alpha is i times a real matrix): the magnetic field
    # (-mu_mag . B with mu_mag = -(i/2) L), the vector potential (-i A . nabla), and the nuclear momentum
    # (-i P . Gamma / M). Only nuclear displacement moves the atomic orbitals.
    assert {key: (r.imaginary, r.basis_dependent) for key, r in ORBITAL_RESPONSE.items()} == {
        'geom': (False, True), 'F_el': (False, False), 'F_mag': (True, False), 'F_mom': (True, False),
        'P_nuc': (True, False)}


@pytest.mark.parametrize('orbitals', ['non-canonical', 'canonical'])
def test_nuclear_response_solves_master_equation(reference, orbitals):
    derivative, m = reference
    F_alpha, S_alpha = _nuclear_derivatives(m)
    kernel = derivative._build_cphf_kernel(m, ORBITAL_RESPONSE['geom'])
    U_all = derivative._solve_cphf(m, kernel, F_alpha, S_alpha, orbitals)
    assert len(U_all) == 3 * m.natom
    for U, F, S in zip(U_all, F_alpha, S_alpha):
        assert np.max(np.abs(_master_equation_residual(derivative, m, U, F, S))) < 1e-10
        # Real response, U* = U: orthonormality is U + U^T = -S. The solved occupied-virtual blocks satisfy it by
        # construction; the dependent and fixed blocks must too.
        assert np.max(np.abs(U + U.T + S)) < 1e-10
        # The determined dependent pairs keep the Fock matrix diagonal.
        mask = _off_diagonal_pairs(m, orbitals)
        if mask.any():
            assert np.max(np.abs(_fock_derivative(derivative, m, U, F)[mask])) < 1e-10


@pytest.mark.parametrize('orbitals', ['non-canonical', 'canonical'])
def test_magnetic_response_solves_master_equation(reference, orbitals):
    derivative, m = reference
    f = _magnetic_derivatives(m)
    zero = np.zeros_like(f[0])
    kernel = derivative._build_cphf_kernel(m, ORBITAL_RESPONSE['F_mag'])
    u_all = derivative._solve_cphf(m, kernel, f, orbitals=orbitals)
    for u, f_a in zip(u_all, f):
        # The solver returns the imaginary parts: U = i u for dH/dB = i f.
        assert np.max(np.abs(_master_equation_residual(derivative, m, 1j * u, 1j * f_a, zero))) < 1e-10
        # Orthonormality U* + U^T = 0 with U = i u: u is symmetric.
        assert np.max(np.abs(u - u.T)) < 1e-10
        mask = _off_diagonal_pairs(m, orbitals)
        if mask.any():
            assert np.max(np.abs(_fock_derivative(derivative, m, 1j * u, 1j * f_a)[mask])) < 1e-10
        # The perturbation is nonzero, so a vanishing response would pass the checks above trivially.
        assert np.max(np.abs(u)) > 1e-3


def test_canonical_dependent_pairs(reference):
    # Canonical orbitals keep the perturbed Fock matrix diagonal; the occupied-occupied response then follows from
    # (eps_j - eps_i) U_ij = F^alpha_ij - S^alpha_ij eps_j + (orbital-relaxation terms), and its diagonal from
    # orthonormality alone, U_ii = -S_ii / 2. Checked here on the diagonal and against the non-canonical choice.
    derivative, m = reference
    F_alpha, S_alpha = _nuclear_derivatives(m)
    kernel = derivative._build_cphf_kernel(m, ORBITAL_RESPONSE['geom'])
    canonical = derivative._solve_cphf(m, kernel, F_alpha, S_alpha, 'canonical')
    non_canonical = derivative._solve_cphf(m, kernel, F_alpha, S_alpha, 'non-canonical')
    for U_c, U_n, S in zip(canonical, non_canonical, S_alpha):
        assert np.allclose(np.diag(U_c), -0.5 * np.diag(S), atol=1e-12)
        # The independent virtual-occupied block does not depend on the choice.
        assert np.allclose(U_c[m.v, m.o], U_n[m.v, m.o], atol=1e-12)
        # Non-canonical: rotations within the active occupied block are fixed by orthonormality alone.
        assert np.allclose(U_n[m.o_, m.o_], -0.5 * S[m.o_, m.o_], atol=1e-12)


def test_orbital_hessian_shared_by_kind(reference):
    # A' and A'' depend only on whether the perturbation is real or imaginary.
    derivative, m = reference
    nuclear = derivative._build_cphf_kernel(m, ORBITAL_RESPONSE['geom'])
    electric = derivative._build_cphf_kernel(m, ORBITAL_RESPONSE['F_el'])
    magnetic = derivative._build_cphf_kernel(m, ORBITAL_RESPONSE['F_mag'])
    assert nuclear.A is electric.A and nuclear.G is electric.G
    assert magnetic.A is not nuclear.A
    assert electric.response is ORBITAL_RESPONSE['F_el']


def test_solver_errors(reference):
    derivative, m = reference
    F_alpha, S_alpha = _nuclear_derivatives(m)
    nuclear = derivative._build_cphf_kernel(m, ORBITAL_RESPONSE['geom'])
    electric = derivative._build_cphf_kernel(m, ORBITAL_RESPONSE['F_el'])
    with pytest.raises(ValueError, match='nuclear position is basis dependent'):
        derivative._solve_cphf(m, nuclear, F_alpha)
    with pytest.raises(ValueError, match='electric field is not basis dependent'):
        derivative._solve_cphf(m, electric, F_alpha, S_alpha)
    giao = dataclasses.replace(ORBITAL_RESPONSE['F_mag'], basis_dependent=True)
    with pytest.raises(NotImplementedError, match='field-dependent orbitals'):
        derivative._solve_cphf(m, derivative._build_cphf_kernel(m, giao), F_alpha, S_alpha)
    # The real and imaginary forms both rest on a real reference.
    complex_m = SimpleNamespace(**{**vars(m), 'C': m.C.astype(complex)})
    with pytest.raises(ValueError, match='real reference orbitals'):
        derivative._solve_cphf(complex_m, electric, F_alpha)


def test_parallel_fill_matches_serial(reference):
    derivative, m = reference
    F_alpha, S_alpha = _nuclear_derivatives(m)
    kernel = derivative._build_cphf_kernel(m, ORBITAL_RESPONSE['geom'])
    serial = derivative._solve_cphf(m, kernel, F_alpha, S_alpha, 'canonical')
    parallel = derivative._solve_cphf(m, kernel, F_alpha, S_alpha, 'canonical', num_processes=2)
    # Equal to rounding: the arrays sent to the workers are made contiguous, which changes the summation order.
    assert max(np.max(np.abs(a - b)) for a, b in zip(serial, parallel)) < 1e-12
