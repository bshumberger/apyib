import numpy as np
import psi4
import pytest
import apyib
from ..data.molecules import moldict

# Two atoms with charges and positions chosen so every entry can be worked by hand.
geom = np.array([[1.0, 2.0, 3.0],
                 [0.0, 0.0, 1.0]])
Z = np.array([2.0, 1.0])


def test_AAT_nuclear_term():
    # J[lambda alpha][beta] = 1/4 sum_gamma epsilon[alpha, beta, gamma] R[lambda, gamma] Z[lambda].
    # Atom 1 (Z = 2, R = (1, 2, 3)):
    #   alpha = x: beta = y -> eps_xyz R_z = 3, 1/4 * 3 * 2 = 1.5;  beta = z -> eps_xzy R_y = -2, -1.0
    #   alpha = y: beta = x -> eps_yxz R_z = -3, -1.5;              beta = z -> eps_yzx R_x = 1, 0.5
    #   alpha = z: beta = x -> eps_zxy R_y = 2, 1.0;                beta = y -> eps_zyx R_x = -1, -0.5
    # Atom 2 (Z = 1, R = (0, 0, 1)): only R_z survives, so J[x][y] = 1/4, J[y][x] = -1/4.
    J_ref = np.array([[ 0.0,   1.5,  -1.0],
                      [-1.5,   0.0,   0.5],
                      [ 1.0,  -0.5,   0.0],
                      [ 0.0,   0.25,  0.0],
                      [-0.25,  0.0,   0.0],
                      [ 0.0,   0.0,   0.0]])
    J = apyib.perturbations.compute_AAT_nuclear_term(geom, Z)
    assert J.shape == (6, 3)
    assert np.max(np.abs(J - J_ref)) < 1e-15


def test_VG_APT_nuclear_term():
    # N[lambda alpha][beta] = Z[lambda] delta[alpha, beta], independent of position.
    N_ref = np.array([[2.0, 0.0, 0.0],
                      [0.0, 2.0, 0.0],
                      [0.0, 0.0, 2.0],
                      [1.0, 0.0, 0.0],
                      [0.0, 1.0, 0.0],
                      [0.0, 0.0, 1.0]])
    N = apyib.perturbations.compute_VG_APT_nuclear_term(geom, Z)
    assert N.shape == (6, 3)
    assert np.max(np.abs(N - N_ref)) < 1e-15


def test_field_perturbations():
    # The AAT is the derivative overlap itself; the VG APT carries -2 i e hbar / m, so twice the imaginary part.
    magnetic = apyib.perturbations.MAGNETIC_FIELD
    vector_potential = apyib.perturbations.VECTOR_POTENTIAL
    assert (magnetic.name, magnetic.field_key, magnetic.overlap_prefactor) == ('AAT', 'F_mag', 1)
    assert (vector_potential.name, vector_potential.field_key, vector_potential.overlap_prefactor) == ('VG APT', 'F_mom', 2)
    assert magnetic.compute_nuclear_term is apyib.perturbations.compute_AAT_nuclear_term
    assert vector_potential.compute_nuclear_term is apyib.perturbations.compute_VG_APT_nuclear_term


def test_magnetic_gauge_origin():
    # The origin moves only for the distributed origin with a gauge origin given; otherwise it is the coordinate origin.
    origin = [0.5, -1.0, 2.0]
    compute = apyib.perturbations.compute_magnetic_gauge_origin
    assert np.array_equal(compute({}), np.zeros(3))
    assert np.array_equal(compute({'magnetic_gauge_origin': 'common-origin'}), np.zeros(3))
    assert np.array_equal(compute({'magnetic_gauge_origin': 'distributed-origin'}), np.zeros(3))
    assert np.array_equal(compute({'magnetic_gauge_origin': 'distributed-origin', 'gauge_origin': origin}),
                          np.array(origin))


@pytest.mark.parametrize('setting', [None, 'common-origin', 'GIAO'])
def test_ignored_gauge_origin_raises(setting):
    # A gauge origin without the distributed origin would be ignored, so it raises: in the rule itself, and when the
    # Hamiltonian is built, with or without a magnetic field.
    origin = [0.5, -1.0, 2.0]
    parameters = {'gauge_origin': origin} if setting is None else {'magnetic_gauge_origin': setting,
                                                                  'gauge_origin': origin}
    with pytest.raises(ValueError, match='distributed-origin'):
        apyib.perturbations.compute_magnetic_gauge_origin(parameters)
    psi4.core.be_quiet()
    hamiltonian_parameters = {'geom': moldict['H2O'], 'basis': 'STO-3G', 'method': 'RHF', 'e_convergence': 1e-10,
                              'd_convergence': 1e-10, 'DIIS': True, 'freeze_core': False, 'F_el': [0.0, 0.0, 0.0],
                              'F_mag': [0.0, 0.0, 0.0], 'max_iterations': 120, **parameters}
    with pytest.raises(ValueError, match='distributed-origin'):
        apyib.hamiltonian.Hamiltonian(hamiltonian_parameters)
