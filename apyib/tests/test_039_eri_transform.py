"""Contains tests of the AO-to-MO two-electron transform and the spin-orbital integrals."""

import numpy as np
import psi4
import pytest

import apyib
from apyib.utils import compute_ERI_MO, compute_ERI_SO, compute_F_SO
from ..data.molecules import moldict


@pytest.fixture(scope='module')
def scf():
    psi4.core.be_quiet()
    parameters = {'geom': moldict['H2O'], 'basis': 'STO-3G', 'method': 'RHF', 'e_convergence': 1e-12,
                  'd_convergence': 1e-12, 'DIIS': True, 'freeze_core': False, 'max_iterations': 120}
    wfn = apyib.hf_wfn.hf_wfn(apyib.hamiltonian.Hamiltonian(parameters))
    E_SCF, C = wfn.solve_SCF(parameters)
    return wfn, E_SCF, C


def test_identity_orbitals_give_the_ao_integrals_reordered(scf):
    # With phi_p = chi_p, <pq|rs> is the AO integral (pr|qs).
    wfn = scf[0]
    ERI_AO = wfn.H.ERI
    ERI_MO = compute_ERI_MO(ERI_AO, np.eye(wfn.nbf))
    assert np.array_equal(ERI_MO, ERI_AO.swapaxes(1, 2))
    p, q, r, s = 0, 3, 1, 5
    assert ERI_MO[p, q, r, s] == ERI_AO[p, r, q, s]


def test_complex_orbitals_match_the_definition(scf):
    # <pq|rs> = sum C*_mu,p C*_nu,q (mu lambda|nu sigma) C_lambda,r C_sigma,s, written as one contraction. Complex,
    # non-square C (fewer orbitals than basis functions): a misplaced conjugate or a swapped index fails here.
    ERI_AO = scf[0].H.ERI
    rng = np.random.default_rng(39)
    C = rng.standard_normal((ERI_AO.shape[0], 4)) + 1j * rng.standard_normal((ERI_AO.shape[0], 4))
    expected = np.einsum('mp,nq,mlng,lr,gs->pqrs', np.conjugate(C), np.conjugate(C), ERI_AO, C, C)
    assert np.allclose(compute_ERI_MO(ERI_AO, C), expected, atol=1e-12)


def test_scf_energy_from_the_mo_integrals(scf):
    # E = 2 sum_i h_ii + sum_ij (2 <ij|ij> - <ij|ji>): Coulomb from <ij|ij>, exchange from <ij|ji>. Reading the
    # chemist ordering as <pq|rs> would swap the two and miss the SCF energy.
    wfn, E_SCF, C = scf
    o = slice(0, wfn.ndocc)
    h = C.T @ (wfn.H.T + wfn.H.V) @ C
    ERI = compute_ERI_MO(wfn.H.ERI, C)
    E = (2 * np.trace(h[o, o]) + 2 * np.einsum('ijij->', ERI[o, o, o, o]) - np.einsum('ijji->', ERI[o, o, o, o]))
    assert abs(E - E_SCF.real) < 1e-10


def test_real_orbital_symmetries(scf):
    # Real orbitals: <pq|rs> = <rs|pq> (bra-ket exchange) = <qp|sr> (electron exchange).
    wfn, _, C = scf
    ERI = compute_ERI_MO(wfn.H.ERI, C)
    assert np.allclose(ERI, ERI.transpose(2, 3, 0, 1), atol=1e-12)
    assert np.allclose(ERI, ERI.transpose(1, 0, 3, 2), atol=1e-12)


def test_active_orbitals_are_a_block_of_all_orbitals(scf):
    # The correlated wavefunctions pass the active orbitals only (frozen core dropped).
    wfn, _, C = scf
    active = slice(1, wfn.nbf)
    assert np.allclose(compute_ERI_MO(wfn.H.ERI, C[:, active]), compute_ERI_MO(wfn.H.ERI, C)[active, active, active, active],
                       atol=1e-12)


def test_spin_orbital_integrals_by_hand():
    # Spin orbital p is spatial p//2, alpha for even p and beta for odd. Electron 1 carries p and r, electron 2 q and s.
    rng = np.random.default_rng(1)
    ERI_MO = rng.standard_normal((2, 2, 2, 2)) + 1j * rng.standard_normal((2, 2, 2, 2))
    ERI_SO = compute_ERI_SO(ERI_MO)
    assert ERI_SO.shape == (4, 4, 4, 4)
    assert ERI_SO[0, 0, 0, 0] == ERI_MO[0, 0, 0, 0]  # <aa|aa>
    assert ERI_SO[0, 1, 0, 1] == ERI_MO[0, 0, 0, 0]  # <ab|ab>: Coulomb between opposite spins survives
    assert ERI_SO[0, 3, 2, 1] == ERI_MO[0, 1, 1, 0]  # <ab|ab>
    assert ERI_SO[0, 2, 2, 0] == ERI_MO[0, 1, 1, 0]  # <aa|aa>: exchange between equal spins survives
    assert ERI_SO[0, 1, 1, 0] == 0                  # <ab|ba>: exchange between opposite spins vanishes
    assert ERI_SO[0, 0, 1, 1] == 0                  # <aa|bb>: each electron changes spin (kept by the chemist rule)
    nonzero = [(p, q, r, s) for p in range(4) for q in range(4) for r in range(4) for s in range(4)
               if p % 2 == r % 2 and q % 2 == s % 2]
    assert np.count_nonzero(ERI_SO) == len(nonzero) == 64


def test_spin_orbital_antisymmetrized_integrals_vanish_for_a_repeated_orbital(scf):
    # <pp||rs> = <pp|rs> - <pp|sr> = 0: two electrons cannot occupy one spin orbital.
    wfn, _, C = scf
    ERI_SO = compute_ERI_SO(compute_ERI_MO(wfn.H.ERI, C))
    G = ERI_SO - ERI_SO.swapaxes(2, 3)
    assert np.allclose(np.einsum('pprs->prs', G), 0, atol=1e-12)


def test_spin_orbital_fock_matrix_by_hand():
    F_MO = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert np.array_equal(compute_F_SO(F_MO), np.array([[1.0, 0.0, 2.0, 0.0],
                                                        [0.0, 1.0, 0.0, 2.0],
                                                        [3.0, 0.0, 4.0, 0.0],
                                                        [0.0, 3.0, 0.0, 4.0]]))
