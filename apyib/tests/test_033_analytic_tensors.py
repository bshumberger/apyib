import numpy as np
import psi4
import pytest
import apyib
from apyib.analytic_tensors import AnalyticTensor
from apyib.perturbations import MAGNETIC_FIELD, VECTOR_POTENTIAL
from apyib.vcd import compute_distributed_origin_term
from ..data.molecules import *

# The analytic RHF, MP2, CID, and CISD AAT and VG APT (analytic_tensors.AnalyticTensor) against the finite-difference
# tensors, which share no algebra with them, and against the origin shift that ties the two gauges together. Moving the
# magnetic origin by Y changes the operator (1/2)(L + eps R_O nabla) by (1/2) eps Y nabla, and the vector-potential
# operator is -nabla, so the magnetic response changes by exactly -(1/2) eps Y times the vector-potential response, in
# any basis. Carried through the contraction (overlap prefactors 1 and 2):
#
#   I^common[lambda alpha, beta] = I^DO[lambda alpha, beta] + (1/4) sum eps[beta, gamma, delta] Y[lambda, gamma]
#                                                                       P^VG,el[lambda alpha, delta],
#
# and the nuclear parts satisfy the same relation with P^VG,nuc = Z delta. This is Stephens, J. Phys. Chem. 91, 1712
# (1987), Eq. 26, holding exactly here because the VG APT is the response to the operator the shift adds. For the
# correlated methods it holds term by term as well: every field-dependent quantity (U_F, df/dF, d<ab|ij>/dF, dt1/dF,
# dt2/dF) is linear in the field operator.

METHODS = ['RHF', 'MP2', 'CID', 'CISD']


def _parameters(molecule, freeze_core=False, method='RHF'):
    return {'geom': moldict[molecule], 'basis': 'STO-3G', 'method': method, 'e_convergence': 1e-12,
            'd_convergence': 1e-12, 'DIIS': True, 'freeze_core': freeze_core, 'F_el': [0.0, 0.0, 0.0],
            'F_mag': [0.0, 0.0, 0.0], 'F_mom': [0.0, 0.0, 0.0], 'max_iterations': 120}


def _finite_difference_tensor(parameters, perturbation, normalization='full', step=0.0001, route='spatial'):
    E_list, T_list, C, basis = apyib.energy.energy(parameters)
    wfn = apyib.hf_wfn.hf_wfn(apyib.hamiltonian.Hamiltonian(parameters))
    displaced = apyib.fin_diff.finite_difference(parameters, basis, C).compute_displaced_wavefunctions(
        perturbation, step, step)
    tensor = apyib.fin_diff_tensors.FiniteDifferenceTensor(parameters, perturbation, wfn, C, basis, T_list, displaced)
    return tensor.compute_tensor(route, normalization)


@pytest.fixture(scope='module', params=METHODS)
def h2o2_tensors(request):
    psi4.core.be_quiet()
    parameters = _parameters('H2O2', method=request.param)
    I, J = AnalyticTensor(parameters, MAGNETIC_FIELD).compute_tensor()
    I_DO, J_DO = AnalyticTensor(parameters, MAGNETIC_FIELD).compute_tensor(gauge='distributed-origin')
    P, N = AnalyticTensor(parameters, VECTOR_POTENTIAL).compute_tensor()
    geom = np.array(psi4.geometry(parameters['geom']).geometry().np)
    return parameters, geom, I, J, I_DO, J_DO, P, N


@pytest.mark.parametrize('method, normalization', [('RHF', 'full'), ('MP2', 'full'), ('MP2', 'intermediate'),
                                                   ('CID', 'full'), ('CID', 'intermediate'),
                                                   ('CISD', 'full'), ('CISD', 'intermediate')])
@pytest.mark.parametrize('freeze_core', [False, True], ids=['all-electron', 'frozen-core'])
@pytest.mark.parametrize('orbitals', ['non-canonical', 'canonical'])
@pytest.mark.parametrize('perturbation', [MAGNETIC_FIELD, VECTOR_POTENTIAL], ids=['AAT', 'VG-APT'])
def test_common_origin_matches_finite_difference(perturbation, orbitals, freeze_core, method, normalization):
    psi4.core.be_quiet()
    parameters = _parameters('H2O', freeze_core, method)
    electronic, nuclear = AnalyticTensor(parameters, perturbation).compute_tensor(normalization, orbitals)
    fd_electronic, fd_nuclear = _finite_difference_tensor(parameters, perturbation, normalization)
    assert np.max(np.abs(electronic)) > 0.1
    assert np.max(np.abs(electronic - fd_electronic)) < 1e-6
    assert np.max(np.abs(nuclear - fd_nuclear)) < 1e-12


@pytest.mark.parametrize('method', ['CID', 'CISD'])
@pytest.mark.parametrize('perturbation', [MAGNETIC_FIELD, VECTOR_POTENTIAL], ids=['AAT', 'VG-APT'])
def test_h2o2_canonical_matches_finite_difference(perturbation, method):
    # H2O2 has no symmetry, so the canonical U^F_ac term of the doubles normalization, zero for H2O by symmetry, is
    # nonzero here (about 2e-3 in the tensor). The finite difference takes a step of 1e-6 for both perturbations:
    # at 1e-4 the nuclear-step truncation of the correlated part alone is up to 2e-4 for this molecule. The step is
    # the one of Shumberger et al., "Analytic Computation of Vibrational Circular Dichroism Spectra Using
    # Configuration Interaction Methods" (J. Phys. Chem. A), whose H2O2 comparison uses 1e-6.
    psi4.core.be_quiet()
    parameters = _parameters('H2O2', method=method)
    electronic, nuclear = AnalyticTensor(parameters, perturbation).compute_tensor('full', 'canonical')
    fd_electronic, fd_nuclear = _finite_difference_tensor(parameters, perturbation, step=1e-6, route='spatial_LU')
    assert np.max(np.abs(electronic)) > 0.1
    assert np.max(np.abs(electronic - fd_electronic)) < 1e-6
    assert np.max(np.abs(nuclear - fd_nuclear)) < 1e-12


@pytest.mark.parametrize('method', METHODS)
def test_distributed_origin_matches_finite_difference(method):
    # Row block of atom A from a finite difference with the magnetic origin on A. The nuclear part is zero: each atom
    # sits at its own origin.
    psi4.core.be_quiet()
    parameters = _parameters('H2O', method=method)
    electronic, nuclear = AnalyticTensor(parameters, MAGNETIC_FIELD).compute_tensor(gauge='distributed-origin')
    geom = np.array(psi4.geometry(parameters['geom']).geometry().np)
    Z = np.array([8.0, 1.0, 1.0])
    for A in range(len(geom)):
        shifted = dict(parameters, magnetic_gauge_origin='distributed-origin', gauge_origin=list(geom[A]))
        fd_electronic, fd_nuclear = _finite_difference_tensor(shifted, MAGNETIC_FIELD)
        rows = slice(3 * A, 3 * A + 3)
        assert np.max(np.abs(electronic[rows] - fd_electronic[rows])) < 1e-6
        # The finite-difference nuclear part is measured from the same origin, R_A: J = 1/4 eps (R_lambda - R_A) Z,
        # written out row by row. Atom A's own rows vanish; the others do not, so the shift is really tested.
        expected = np.zeros((3 * len(geom), 3))
        for lambd in range(len(geom)):
            x, y, z = (geom[lambd] - geom[A]) * Z[lambd] / 4
            expected[3 * lambd:3 * lambd + 3] = [[0, z, -y], [-z, 0, x], [y, -x, 0]]
        assert np.max(np.abs(expected)) > 0.1
        assert not expected[rows].any()
        assert np.max(np.abs(fd_nuclear - expected)) < 1e-12
    assert not nuclear.any()


@pytest.mark.parametrize('method', ['CID', 'CISD'])
def test_ci_response_converges_without_diis(method):
    # DIIS extrapolates to where the residual vanishes whatever update it is given, so adding residual / D_ijab with the
    # wrong sign still reaches the right answer with DIIS on. Without DIIS only the correct update converges to the same
    # tensor.
    psi4.core.be_quiet()
    parameters = _parameters('H2O', method=method)
    with_diis, _ = AnalyticTensor(parameters, MAGNETIC_FIELD).compute_tensor()
    without_diis, _ = AnalyticTensor(dict(parameters, DIIS=False), MAGNETIC_FIELD).compute_tensor()
    assert np.max(np.abs(with_diis)) > 0.1
    assert np.max(np.abs(with_diis - without_diis)) < 1e-8


def test_origin_shift_is_exact(h2o2_tensors):
    parameters, geom, I, J, I_DO, J_DO, P, N = h2o2_tensors
    # The two gauges really differ, so the identity is not satisfied trivially.
    assert np.max(np.abs(I - I_DO)) > 1e-2
    assert np.max(np.abs(I - (I_DO + compute_distributed_origin_term(geom, P)))) < 1e-10
    assert np.max(np.abs(J - (J_DO + compute_distributed_origin_term(geom, N)))) < 1e-12


def test_distributed_origin_term_by_hand():
    # One atom at Y = (0, 0, 2) with P = 1 everywhere: term[alpha, beta] = (1/4) sum_d eps[beta, z, d] * 2.
    # beta = x: eps[x, z, y] = -1 -> -1/2; beta = y: eps[y, z, x] = +1 -> +1/2; beta = z: 0. Same for every alpha.
    term = compute_distributed_origin_term(np.array([[0.0, 0.0, 2.0]]), np.ones((3, 3)))
    assert np.array_equal(term, np.tile([-0.5, 0.5, 0.0], (3, 1)))


def test_vcd_gauges_agree(h2o2_tensors):
    # With the VG APT the distributed-origin rotational strengths equal the common-origin ones; passing the
    # distributed-origin AAT without its gauge does not.
    parameters, geom, I, J, I_DO, J_DO, P, N = h2o2_tensors
    Hessian = apyib.analytic_hessian.EnergyHessian(parameters).compute_hessian(apyib.perturbations.HESSIAN)
    spectrum = apyib.vcd.vcd(parameters)
    w, D, R = spectrum.compute_vcd_from_input(Hessian, P + N, I, J)
    w_DO, D_DO, R_DO = spectrum.compute_vcd_from_input(Hessian, P + N, I_DO, J_DO, gauge='distributed-origin')
    _, _, R_wrong = spectrum.compute_vcd_from_input(Hessian, P + N, I_DO, J_DO)
    assert np.max(np.abs(R)) > 1
    assert np.max(np.abs(R - R_DO)) < 1e-8
    assert np.max(np.abs(w - w_DO)) == 0 and np.max(np.abs(D - D_DO)) == 0
    assert np.max(np.abs(R - R_wrong)) > 1


def test_errors(h2o2_tensors):
    parameters = h2o2_tensors[0]
    vector_potential = AnalyticTensor(parameters, VECTOR_POTENTIAL)
    with pytest.raises(ValueError, match='VG APT has no gauge origin'):
        vector_potential.compute_tensor(gauge='distributed-origin')
    with pytest.raises(ValueError, match="Unknown gauge 'common'"):
        vector_potential.compute_tensor(gauge='common')
    with pytest.raises(ValueError, match="Unknown normalization 'none'"):
        vector_potential.compute_tensor(normalization='none')
    with pytest.raises(NotImplementedError, match="MP2_SO has no analytic AAT or VG APT"):
        AnalyticTensor(dict(parameters, method='MP2_SO'), MAGNETIC_FIELD).compute_tensor()
    zero = np.zeros((12, 3))
    with pytest.raises(ValueError, match="Unknown gauge 'DO'"):
        apyib.vcd.vcd(parameters).compute_vcd_from_input(np.eye(12), zero, zero, zero, gauge='DO')
