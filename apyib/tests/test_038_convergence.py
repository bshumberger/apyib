"""Contains tests of the convergence criteria: the correlated thresholds and the raise when a solver does not converge."""

import numpy as np
import psi4
import pytest

import apyib
from apyib.analytic_tensors import AnalyticTensor
from apyib.perturbations import MAGNETIC_FIELD
from apyib.utils import ConvergenceError, get_correlated_convergence
from ..data.molecules import moldict

# Unreachable: a change is never below zero, so a solver given this threshold runs to max_iterations and must
# raise. Any positive threshold can be met, since a change can reach exactly zero in floating point.
UNREACHABLE = 0.0


def _parameters(method='RHF', **changes):
    parameters = {'geom': moldict['H2O'], 'basis': 'STO-3G', 'method': method, 'e_convergence': 1e-10,
                  'd_convergence': 1e-10, 'DIIS': True, 'freeze_core': False, 'max_iterations': 60}
    parameters.update(changes)
    return parameters


def test_convergence_error_reports_every_criterion():
    error = ConvergenceError('CISD', 50, {'E': 1e-9, 't1': 3e-6, 't2': 2e-9}, {'E': 1e-8, 't1': 1e-8, 't2': 1e-8})
    assert isinstance(error, RuntimeError)
    assert (error.solver, error.iterations) == ('CISD', 50)
    assert str(error) == ("CISD did not converge in 50 iterations: |delta E| = 1.00e-09 (threshold 1e-08), "
                          "|delta t1| = 3.00e-06 (threshold 1e-08, not met), |delta t2| = 2.00e-09 (threshold 1e-08).")


def test_correlated_thresholds_default_to_the_scf_ones():
    assert get_correlated_convergence({'e_convergence': 1e-8, 'd_convergence': 1e-7}) == (1e-8, 1e-7)
    assert get_correlated_convergence({'e_convergence': 1e-8, 'd_convergence': 1e-7,
                                       'e_convergence_correlated': None, 't_convergence': None}) == (1e-8, 1e-7)
    assert get_correlated_convergence({'e_convergence': 1e-8, 'd_convergence': 1e-7,
                                       'e_convergence_correlated': 1e-11, 't_convergence': 1e-9}) == (1e-11, 1e-9)


def test_scf_raises():
    psi4.core.be_quiet()
    with pytest.raises(ConvergenceError, match='SCF did not converge in 3 iterations') as caught:
        apyib.energy.energy(_parameters(max_iterations=3))
    assert set(caught.value.changes) == {'E', 'D'}
    assert caught.value.thresholds == {'E': 1e-10, 'D': 1e-10}


@pytest.mark.parametrize('method, solver, amplitudes', [('CID', 'CID', {'t2'}), ('CISD', 'CISD', {'t1', 't2'}),
                                                        ('CID_SO', 'CID (SO)', {'t2'}),
                                                        ('CISD_SO', 'CISD (SO)', {'t1', 't2'}),
                                                        ('CCSD_SO', 'CCSD (SO)', {'t1', 't2'})])
def test_correlated_solvers_raise(method, solver, amplitudes):
    # The SCF converges with its own thresholds; the amplitudes cannot meet t_convergence, so the correlated solver
    # runs to max_iterations and raises, reporting every amplitude block it tests (t1 included for CISD and CCSD).
    psi4.core.be_quiet()
    with pytest.raises(ConvergenceError) as caught:
        apyib.energy.energy(_parameters(method, t_convergence=UNREACHABLE))
    error = caught.value
    assert error.solver == solver and error.iterations == 60
    assert set(error.changes) == {'E'} | amplitudes
    assert all(error.thresholds[a] == UNREACHABLE for a in amplitudes) and error.thresholds['E'] == 1e-10


def test_correlated_energy_threshold_is_used():
    # A zero threshold is honored, not read as "not given".
    psi4.core.be_quiet()
    with pytest.raises(ConvergenceError, match=r'\|delta E\| = .* \(threshold 0e\+00, not met\)'):
        apyib.energy.energy(_parameters('CID', e_convergence_correlated=UNREACHABLE))


def test_lambda_raises(monkeypatch):
    # Only the Lambda solve gets the unreachable threshold, so the t amplitudes converge first.
    psi4.core.be_quiet()
    solve_lambda = apyib.cc_wfn.cc_wfn._solve_lambda_SO

    def unreachable_lambda(self, *args, **kwargs):
        self.parameters = dict(self.parameters, t_convergence=UNREACHABLE)
        return solve_lambda(self, *args, **kwargs)

    monkeypatch.setattr(apyib.cc_wfn.cc_wfn, '_solve_lambda_SO', unreachable_lambda)
    parameters = _parameters('CCSD_SO')
    wfn = apyib.hf_wfn.hf_wfn(apyib.hamiltonian.Hamiltonian(parameters))
    wfn.solve_SCF(parameters)
    with pytest.raises(ConvergenceError) as caught:
        apyib.cc_wfn.cc_wfn(parameters, wfn).solve_CCSD_SO(solving_lambda=True)
    assert caught.value.solver == 'CCSD Lambda (SO)'
    assert set(caught.value.changes) == {'E', 'l1', 'l2'}


@pytest.mark.parametrize('method, response, derivatives', [('CID', '_cid_amplitude_response', {'dE', 'dt2'}),
                                                           ('CISD', '_cisd_amplitude_response', {'dE', 'dt1', 'dt2'})])
def test_analytic_amplitude_responses_raise(monkeypatch, method, response, derivatives):
    # Only the amplitude response gets the unreachable threshold, so the CI amplitudes converge first. It used to
    # print "Not converged." and carry on.
    psi4.core.be_quiet()
    solve_response = getattr(AnalyticTensor, response)

    def unreachable_response(self, *args, **kwargs):
        self.parameters = dict(self.parameters, t_convergence=UNREACHABLE)
        return solve_response(self, *args, **kwargs)

    monkeypatch.setattr(AnalyticTensor, response, unreachable_response)
    with pytest.raises(ConvergenceError) as caught:
        AnalyticTensor(_parameters(method), MAGNETIC_FIELD).compute_tensor()
    assert caught.value.solver == f'{method} amplitude response'
    assert set(caught.value.changes) == derivatives


def test_complex_amplitudes_report_a_real_norm():
    # In a magnetic field the amplitudes are complex. The change is measured as sqrt(sum |t_old - t|^2), a real,
    # non-negative number; the former sqrt(sum (t_old - t)^2) was complex, and its real and imaginary parts could cancel.
    psi4.core.be_quiet()
    with pytest.raises(ConvergenceError) as caught:
        apyib.energy.energy(_parameters('CID', F_mag=[0.0, 0.0, 1e-3], t_convergence=UNREACHABLE))
    norm = caught.value.changes['t2']
    assert np.isrealobj(norm) and norm > 0


def test_left_out_thresholds_reproduce_the_scf_ones():
    psi4.core.be_quiet()
    absent = apyib.energy.energy(_parameters('CISD'))[0]
    given = apyib.energy.energy(_parameters('CISD', e_convergence_correlated=1e-10, t_convergence=1e-10))[0]
    assert absent == given


def test_correlated_thresholds_leave_the_scf_alone():
    # Loose correlated thresholds stop the CID iterations early, changing its energy, but not the SCF's.
    psi4.core.be_quiet()
    tight = apyib.energy.energy(_parameters('CID'))[0]
    loose = apyib.energy.energy(_parameters('CID', e_convergence_correlated=1e-4, t_convergence=1e-3))[0]
    assert loose[0] == tight[0]
    assert abs(loose[1] - tight[1]) > 1e-7
