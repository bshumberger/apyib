"""Contains tests of the optional fields: a field left out of the parameters, or set to None, is no field."""

import numpy as np
import psi4
import pytest

import apyib
from apyib.analytic_gradient import EnergyGradient
from apyib.config import validate_parameters
from apyib.fin_diff import compute_energy_derivative, displace
from apyib.perturbations import DIPOLE_MOMENT, FIELD_PARAMETERS, NUCLEAR_GRADIENT, get_field
from ..data.molecules import moldict


def _parameters(method='RHF', **fields):
    # No field keys unless given.
    parameters = {'geom': moldict['H2O'], 'basis': 'STO-3G', 'method': method, 'e_convergence': 1e-12,
                  'd_convergence': 1e-12, 'DIIS': True, 'freeze_core': False, 'max_iterations': 120}
    parameters.update(fields)
    return parameters


def test_get_field():
    assert np.array_equal(get_field({}, 'F_el'), np.zeros(3))
    assert np.array_equal(get_field({'F_mag': None}, 'F_mag'), np.zeros(3))
    assert np.array_equal(get_field({'F_mom': [0.0, 1e-3, -2e-3]}, 'F_mom'), np.array([0.0, 1e-3, -2e-3]))
    assert get_field({'F_el': [0, 0, 1]}, 'F_el').dtype == np.float64
    with pytest.raises(ValueError, match='three components'):
        get_field({'F_el': [0.0, 0.0]}, 'F_el')
    with pytest.raises(ValueError, match='not a field'):
        get_field({}, 'P_nuc')


@pytest.mark.parametrize('key', FIELD_PARAMETERS)
def test_absent_field_is_zero_field(key):
    # Left out, None, and explicit zeros build the same Hamiltonian, term by term.
    psi4.core.be_quiet()
    absent = apyib.hamiltonian.Hamiltonian(_parameters())
    for value in (None, [0.0, 0.0, 0.0]):
        given = apyib.hamiltonian.Hamiltonian(_parameters(**{key: value}))
        for name in ('T', 'V', 'S', 'ERI'):
            assert np.array_equal(getattr(given, name), getattr(absent, name))
        assert given.E_nuc == absent.E_nuc
    # A nonzero field does change it, so the comparison above can fail.
    on = apyib.hamiltonian.Hamiltonian(_parameters(**{key: [0.0, 0.0, 1e-3]}))
    assert np.max(np.abs(on.V - absent.V)) > 1e-5


@pytest.mark.parametrize('method', ['RHF', 'CISD'])
def test_energy_without_fields(method):
    # The energy with no field keys at all equals the energy with every field given as zero.
    psi4.core.be_quiet()
    zero = {key: [0.0, 0.0, 0.0] for key in FIELD_PARAMETERS}
    E_absent = sum(apyib.energy.energy(_parameters(method))[0])
    E_zero = sum(apyib.energy.energy(_parameters(method, **zero))[0])
    assert E_absent == E_zero


def test_displace_an_absent_field():
    # A field step on parameters without that field starts from zero field; the reference is left untouched.
    reference = _parameters()
    stepped = displace(reference, [('F_el', 2, 1e-4), ('F_mag', 0, -1e-4), ('F_mag', 0, 3e-4)])
    assert stepped['F_el'] == [0.0, 0.0, 1e-4]
    assert stepped['F_mag'] == pytest.approx([2e-4, 0.0, 0.0], abs=1e-18)
    assert 'F_el' not in reference and 'F_mag' not in reference


def test_finite_difference_without_fields():
    # The dipole moment by finite difference steps the electric field from nothing, and matches the analytic one.
    psi4.core.be_quiet()
    parameters = _parameters()
    finite_difference = compute_energy_derivative(parameters, DIPOLE_MOMENT, (0.0001,))
    analytic = EnergyGradient(parameters).compute_gradient(DIPOLE_MOMENT)
    assert np.max(np.abs(analytic)) > 0.1
    assert np.max(np.abs(finite_difference - analytic)) < 1e-7


@pytest.mark.parametrize('value', [None, [0.0, 0.0, 0.0]])
def test_analytic_zero_field_check(value):
    # A field left out, None, or zero passes the zero-field check; a nonzero one raises.
    psi4.core.be_quiet()
    EnergyGradient(_parameters()).compute_gradient(NUCLEAR_GRADIENT)
    EnergyGradient(_parameters(F_mag=value)).compute_gradient(NUCLEAR_GRADIENT)
    with pytest.raises(ValueError, match='F_mom is nonzero'):
        EnergyGradient(_parameters(F_mom=[1e-3, 0.0, 0.0])).compute_gradient(NUCLEAR_GRADIENT)


def test_validate_parameters_without_fields():
    # The fields are not required; left out, they are filled with None, which get_field reads as no field.
    parameters = validate_parameters(_parameters())
    for key in FIELD_PARAMETERS:
        assert parameters[key] is None
        assert np.array_equal(get_field(parameters, key), np.zeros(3))
