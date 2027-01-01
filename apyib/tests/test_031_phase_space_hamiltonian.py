import numpy as np
import psi4
import pytest
import apyib
from ..data.molecules import *

# The nuclear momentum as a perturbation of the Hamiltonian, and the basis-free coupling Gamma it builds
# (Tao et al., J. Chem. Phys. 162, 144111 (2025)).

# Literature masses (u): 16O and 1H from AME2020, electron mass from CODATA 2018. H2O in moldict is ordered O, H, H.
_U_PER_ELECTRON_MASS = 1 / 5.48579909065e-4
_M_O = 15.99491461957 * _U_PER_ELECTRON_MASS
_M_H = 1.00782503223 * _U_PER_ELECTRON_MASS


def _parameters(P_nuc=None):
    parameters = {'geom': moldict["H2O"],
                  'basis': 'STO-3G',
                  'method': 'RHF',
                  'e_convergence': 1e-12,
                  'd_convergence': 1e-12,
                  'DIIS': True,
                  'freeze_core': False,
                  'F_el': [0.0, 0.0, 0.0],
                  'F_mag': [0.0, 0.0, 0.0],
                  'max_iterations': 120,
                  'ps_bf_partitioning_prefactor': 'charge',
                  'ps_bf_locality_factor(beta)': 9.0,
                  'ps_bf_partitioning_factor(sigma)': 2.0,
                  'spherical_grid_points': 302,
                  'radial_grid_points': 75,
                  'grid_pruning_scheme': 'none'}
    if P_nuc is not None:
        parameters['P_nuc'] = P_nuc
    return parameters


@pytest.fixture(scope='module')
def coupling():
    H = apyib.hamiltonian.Hamiltonian(_parameters([[0.0, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.0]]))
    return H.phase_space_coupling


def test_nuclear_masses(coupling):
    assert np.allclose(coupling.masses, [_M_O, _M_H, _M_H], rtol=1e-9, atol=0)


def test_nuclear_kinetic_energy():
    # T_nuc = sum_A P_A^2 / 2M_A.
    H = apyib.hamiltonian.Hamiltonian(_parameters([[0.0, 0.0, 0.3], [0.1, -0.2, 0.0], [0.0, 0.05, -0.1]]))
    T_nuc_ref = 0.3**2 / (2 * _M_O) + (0.1**2 + 0.2**2) / (2 * _M_H) + (0.05**2 + 0.1**2) / (2 * _M_H)
    assert np.isclose(H.T_nuc, T_nuc_ref, rtol=1e-9, atol=0)


def test_momentum_coupling_term():
    # With only P_{H1,y} = 0.2 nonzero, the Hamiltonian gains -i P Gamma_{H1,y} / M_H and nothing else.
    H_ref = apyib.hamiltonian.Hamiltonian(_parameters())
    H = apyib.hamiltonian.Hamiltonian(_parameters([[0.0, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.0]]))
    Gamma_H1_y = H.phase_space_coupling.Gamma[1][1]
    assert np.max(np.abs(Gamma_H1_y)) > 1e-2
    assert np.max(np.abs(H.V - H_ref.V - (-1j * 0.2 * Gamma_H1_y / _M_H))) < 1e-12
    for name in ('T', 'S', 'ERI'):
        assert np.array_equal(getattr(H, name), getattr(H_ref, name))


def test_zero_momentum():
    # At P = 0 the coupling vanishes: no Gamma is built and V is the ordinary one; T_nuc is zero.
    H_ref = apyib.hamiltonian.Hamiltonian(_parameters())
    H = apyib.hamiltonian.Hamiltonian(_parameters([[0.0, 0.0, 0.0]] * 3))
    assert H.phase_space_coupling is None
    assert np.array_equal(H.V, H_ref.V)
    assert H.T_nuc == 0.0
    assert H_ref.phase_space_coupling is None
    assert not hasattr(H_ref, 'T_nuc')


@pytest.mark.parametrize('P_nuc', [[[0.0, 0.0, 0.0]] * 3, [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.01, 0.0]]],
                         ids=['zero', 'nonzero'])
def test_momentum_as_array(P_nuc):
    # The SCF reads P_nuc the same way whether it is a list or a numpy array (an array used to raise in the check
    # for whether P_nuc is given), and the total energy is the same.
    psi4.core.be_quiet()
    energies = []
    for momentum in (P_nuc, np.array(P_nuc)):
        parameters = _parameters(momentum)
        energies.append(apyib.hf_wfn.hf_wfn(apyib.hamiltonian.Hamiltonian(parameters)).solve_SCF(parameters)[0])
    assert energies[0] == energies[1]


def test_nuclear_magnetic_moment_energy():
    # -m^n . B with m^n = sum_A Z_A/(2 M_A) (R_A - R_O) x P_A (Duston et al. 2024, Eq. 49). Only P_{H1,z} = 0.2 and
    # B_x = 0.01: (R x P)_x = R_y P_z - R_z P_y = 0.2 R_y, so E_nuc gains -(1/(2 M_H)) (0.2 R_y) 0.01.
    P_nuc = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.2], [0.0, 0.0, 0.0]]
    field_only = apyib.hamiltonian.Hamiltonian(dict(_parameters(), F_mag=[0.01, 0.0, 0.0]))
    momentum_only = apyib.hamiltonian.Hamiltonian(_parameters(P_nuc))
    both = apyib.hamiltonian.Hamiltonian(dict(_parameters(P_nuc), F_mag=[0.01, 0.0, 0.0]))
    R_y = both.molecule.geometry().np[1, 1]
    assert abs(R_y) > 0.5
    expected = -0.2 * R_y * 0.01 / (2 * _M_H)
    # Absolute tolerance: the difference of two E_nuc near 8 carries ~1e-15 rounding.
    assert np.isclose(both.E_nuc - field_only.E_nuc, expected, rtol=0, atol=1e-13)
    # Either perturbation alone leaves the nuclear energy as it was.
    assert field_only.E_nuc == momentum_only.E_nuc
    # The moment is measured from the gauge origin: with the origin on H1, H1 carries none.
    on_H1 = apyib.hamiltonian.Hamiltonian(dict(_parameters(P_nuc), F_mag=[0.01, 0.0, 0.0],
                                               magnetic_gauge_origin='distributed-origin',
                                               gauge_origin=list(both.molecule.geometry().np[1])))
    assert np.isclose(on_H1.E_nuc, field_only.E_nuc, rtol=0, atol=1e-14)


def test_coupling_is_antisymmetric(coupling):
    # Gamma'_A and Gamma''_A are anti-Hermitian (Eq. 33 and the text after it); in a real AO basis, antisymmetric.
    for Gamma in (coupling.Gamma_translation, coupling.Gamma_rotation, coupling.Gamma):
        assert np.max(np.abs(Gamma)) > 1e-2
        assert np.max(np.abs(Gamma + Gamma.swapaxes(2, 3))) < 1e-12
    assert np.max(np.abs(coupling.Gamma - coupling.Gamma_translation - coupling.Gamma_rotation)) < 1e-14


def test_rotation_factor_sum_rule(coupling):
    # sum_A Gamma''_A = 0 (Eq. 31): the rotation factors carry no linear momentum.
    assert np.max(np.abs(coupling.Gamma_rotation.sum(axis=0))) < 1e-12


def test_Gamma_tilde(coupling):
    # (Gamma_tilde S + S Gamma_tilde) / 2 = Gamma, and zeta_tilde = -Gamma_tilde S Gamma_tilde.
    S = psi4.core.MintsHelper(psi4.core.BasisSet.build(psi4.geometry(moldict["H2O"]), 'BASIS', 'STO-3G')).ao_overlap().np
    G_tilde = coupling.Gamma_tilde
    assert np.max(np.abs(0.5 * (G_tilde @ S + S @ G_tilde) - coupling.Gamma)) < 1e-12
    assert np.max(np.abs(coupling.zeta_tilde + G_tilde @ S @ G_tilde)) < 1e-12


def test_translation_factor_sum_rule(coupling):
    # sum_A Gamma'_A = p / (i hbar) = -nabla (Eqs. 30 and 33), with nabla_mn = <m|d/dr|n> (Psi4 ao_nabla). The grid
    # error of this sum is ~3e-7 on the (302, 75) grid.
    basis = psi4.core.BasisSet.build(psi4.geometry(moldict["H2O"]), 'BASIS', 'STO-3G')
    nabla = np.array([component.np for component in psi4.core.MintsHelper(basis).ao_nabla()])
    assert np.max(np.abs(coupling.Gamma_translation.sum(axis=0) + nabla)) < 1e-5


def test_rotation_sum_rule(coupling):
    # Rotating all nuclei rigidly rotates the electrons, so sum_A R_A x d/dR_A = -r x nabla acting on the electrons, and
    # Gamma, which stands in for d/dR_A, must satisfy sum_A R_A x Gamma_A = -<m|r x nabla|n> (Tao et al. 2025, with
    # L = -i hbar r x nabla). Gamma' alone does not satisfy this; Gamma'' supplies the rest, so this fixes the sign of
    # Gamma'' as the translation rule fixes Gamma'. Psi4's ao_angular_momentum is -<m|r x nabla|n> (checked against a
    # grid integral of r x nabla, 2026-12-18), so the target is +ao_angular_momentum. The grid error is ~4e-7.
    molecule = psi4.geometry(moldict["H2O"])
    R = molecule.geometry().np
    r_x_nabla = -np.array([component.np for component in psi4.core.MintsHelper(
        psi4.core.BasisSet.build(molecule, 'BASIS', 'STO-3G')).ao_angular_momentum()])
    Gamma = coupling.Gamma
    R_x_Gamma = np.array([np.einsum('a,amn->mn', R[:, (k + 1) % 3], Gamma[:, (k + 2) % 3])
                          - np.einsum('a,amn->mn', R[:, (k + 2) % 3], Gamma[:, (k + 1) % 3]) for k in range(3)])
    assert np.max(np.abs(R_x_Gamma)) > 1e-2
    assert np.max(np.abs(R_x_Gamma + r_x_nabla)) < 1e-5
