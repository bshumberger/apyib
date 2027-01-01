"""Contains tests of the vibrational frequencies from a position Hessian."""

import contextlib
import io

import numpy as np
import psi4

import apyib
from apyib.analytic_hessian import EnergyHessian
from apyib.perturbations import HESSIAN
from ..data.molecules import moldict


def test_frequencies_against_psi4():
    # The standard (no nuclear momentum) frequencies against Psi4's harmonic frequencies from its own analytic Hessian.
    # The moldict H2O2 geometry is an RHF/STO-3G minimum (largest gradient 1e-8), so the six vibrations are separated
    # from the translations and rotations as Psi4 separates them; at a non-stationary geometry Psi4 keeps the rotations.
    psi4.core.be_quiet()
    parameters = {'geom': moldict['H2O2'], 'basis': 'STO-3G', 'method': 'RHF', 'e_convergence': 1e-12,
                  'd_convergence': 1e-12, 'DIIS': True, 'freeze_core': False, 'F_el': [0.0, 0.0, 0.0],
                  'F_mag': [0.0, 0.0, 0.0], 'max_iterations': 120}
    position_Hessian = EnergyHessian(parameters).compute_hessian(HESSIAN)
    with contextlib.redirect_stdout(io.StringIO()):
        frequencies, normal_modes = apyib.freq.frequency(parameters).compute_freq_from_input(position_Hessian)

    psi4.core.clean_options()
    psi4.set_options({'basis': 'STO-3G', 'scf_type': 'pk', 'e_convergence': 1e-12, 'd_convergence': 1e-12})
    psi4.geometry(moldict['H2O2'])
    E, wfn = psi4.frequency('scf', return_wfn=True, dertype=2)
    frequencies_ref = np.sort(wfn.frequencies().np)[::-1]

    # Six vibrations, highest first, then the six translations and rotations at zero.
    assert frequencies.shape == (12,)
    assert np.max(np.abs(frequencies[:6] - frequencies_ref)) < 1e-4
    assert np.max(np.abs(frequencies[6:])) < 1e-2
    assert normal_modes.shape == (12, 6)
