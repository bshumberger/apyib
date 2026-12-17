# CLAUDE-HISTORY.md

Code changes made with Claude. Newest first; dates absolute.

## 2026-12-17 -- Finite-difference VG APT route matches the AAT route (branch `lu`, uncommitted)

- `vg_apts_fd.py:compute_spatial_vg_apts`: 24 `I_0D`/`I_D0` lines moved out of the
  `method == 'CISD'` branches; `t1`, `t2` and their R/A differences are raw
  amplitudes; each of 162 term lines carries one N per side of its overlap; the old
  single factor on `I_S0`/`I_0S` removed. Inline normalization block kept.
- `test_025`, `test_026`: intermediate VG APT references regenerated from the fixed
  route.

## 2026-12-17 -- Intermediate normalization in analytic CI AATs and VG APTs (branch `lu`, uncommitted)

- `analytic_aats.py` (`compute_CISD_AATs`, `compute_CID_AATs`) and `analytic_apts.py`
  (`compute_CID_APTs_VG`): the full normalization built for the densities is now
  `N_density` instead of overwriting `N`, so the AAT/APT terms use the requested N.
- `analytic_apts.py:compute_CISD_APTs_VG`: added the `intermediate`/`full` choice of
  `N` (it had none), plus the same `N_density` rename.
- Tests: two intermediate-normalization cases (H2O/STO-3G, frozen core off/on) each
  in `test_020`, `test_021`, `test_025`, `test_026`; references from the
  finite-difference routes at step 1e-4, tolerance 1e-6.

## 2026-12-17 -- Spatial determinant AAT normalization in SO/LU form (branch `lu`, uncommitted)

- `aats.py:compute_spatial_aats`: the inline normalization block is replaced by a
  call to `compute_spatial_normalization` (same formulas; c0 now squared, identical
  for c0 = 1). `t1`, `t2`, and their R/H differences are now raw amplitudes (no N
  inside). Every term line in each overlap block carries one N per side:
  `uu` N*N, `up`/`un` N*N_mp / N*N_mn, `pu`/`nu` N_np*N / N_nn*N, `pp`/`pn`/`np`/`nn`
  displaced pairs (162 lines); the old single factor on the `I_S0`/`I_0S` lines is
  removed. `I_00` unchanged.

## 2026-12-17 -- Cross terms for MP2/CID in the spatial determinant AATs (branch `lu`, uncommitted)

- `aats.py:compute_spatial_aats`: the 24 `I_0D`/`I_D0` lines (12 groups, in the
  `up`, `un`, `pu`, `nu`, `pp`, `pn`, `np`, `nn` blocks) moved unchanged out of the
  `method == 'CISD'` branches to the enclosing level, so MP2 and CID include the
  reference-doubles overlaps. No other line changed.

## 2026-12-17 -- Spatial LU AATs (branch `lu`, uncommitted)

- `aats.py`: added `compute_spatial_normalization` (closed-shell normalization,
  `c0^2 + 2|t1|^2 + 2|t2|^2 - t2* t2_swap`), `convert_spatial_coefficients`
  (spatial biorthonormal update from the red lines of notes §1.3.4, each step
  reading step q-1 copies; frozen core offset as in the SO version),
  `contract_spatial_doubles`, and `compute_spatial_aats_LU` (same structure as
  `compute_SO_aats_LU`, with spatial factors 2 on singles and 2/-1 on doubles).
  Inserted after `compute_SO_aats_LU`; no existing code changed.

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
