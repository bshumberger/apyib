# CLAUDE-HISTORY.md

Code changes made with Claude. Newest first; dates absolute.

## 2026-12-17 -- Frozen core in the LU AAT route (branch `lu`, uncommitted)

- `aats.py:convert_SO_coefficients`: amplitude rows offset by `nf` (occupied spin
  orbital `q` is row `q - nf`); every `s` sum that reads an amplitude row starts at
  `nf`; zero singles sized `(no - nf, nv)`. Core steps (`q < nf`) reduce to the
  `U[q,q]` / `L[q,q]` scaling. Two-line comment added explaining this.
- `aats.py:compute_SO_aats_LU`: caller's zero singles sized `(no - nf, nv)`.

Checked: random complex coefficients against direct determinant sums, frozen 0/2/4,
with and without singles, to <= 5e-13; H2O and H2O2 / STO-3G MP2_SO and CISD_SO
with frozen core against the analytic AATs; non-frozen H2O2 CISD_SO unchanged
(difference 0) from the pre-edit version.

## 2026-11-09 -- Drop Python 3.10 (branch `ci/drop-python-3.10`)

- `.github/workflows/CI.yaml`: test matrix is now Python 3.11 and 3.12.
- `pyproject.toml`: `requires-python = ">=3.11"`; 3.10 classifier removed.
- `readthedocs.yml`, `docs/requirements.yaml`: docs build on Python 3.11.
- `CHANGELOG.md`: `Removed` entry under Unreleased.

Reason: the Psi4 3.10 build on conda-forge no longer imports (see CLAUDE-CURRENT.md,
2026-11-09).
