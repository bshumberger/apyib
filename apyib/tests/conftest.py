"""Contains the fixtures shared by every test."""

import psi4
import pytest


@pytest.fixture(autouse=True)
def clean_psi4_scratch_files():
    # Psi4 keeps its scratch files between calculations in one process, and a later calculation can read a stale one
    # (PSIO_ERROR 18, "Incorrect block end address"): the Psi4 MP2 gradient of test_030 followed by the Psi4 SCF
    # gradient of test_035 fails so. pytest-xdist decides which tests share a worker process, so without this the
    # failure comes and goes with the split. psi4.core.clean() removes the files; nothing held in memory is touched.
    psi4.core.clean()
    yield
