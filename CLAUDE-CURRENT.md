# CLAUDE-CURRENT.md

Current status and open items. Newest first; dates absolute.

## 2026-11-09 -- LU factorization in utils (branch `lu`)

`utils.lu_factorization(A)` factors an overlap matrix as `A = L U` with no row or
column swapping. Inner-loop index fixed (elimination starts at row `C+1`); `L` and
`U` take `np.result_type(A, float)` so complex overlaps keep their imaginary part
and integer input is not rounded. Checked by hand only, not by a test file: real
5x5, complex 5x5, and `[[4,3],[6,3]]` -> `L = [[1,0],[1.5,1]]`,
`U = [[4,3],[0,-1.5]]`.

### TO-DO

- [ ] Test `lu_factorization` through the CCSD AAT work, by user decision. Cover a
      complex overlap there, since that is where the real-only `L` bug would have
      shown.

## 2026-12-07 -- Plan: CI AATs through biorthonormal orbitals (branch `lu`)

The user is implementing this, mostly by hand, on branch `lu`. Derivation:
`~/Documents/Notes/ccsd_finite_difference_aat/theory_fin_diff.tex` (§1.3.3 spin
orbital, §1.3.4 spatial, red lines are code-ready).

- Keep the `AAT` class; its `__init__` already builds every overlap matrix needed.
- One LU factorization and one amplitude conversion per bra-ket overlap matrix
  (`pp`, `pn`, `np`, `nn` per element, plus `pu`, `nu`, `up`, `un`); converted
  amplitudes are not shared between pairs.
- One update function serves bra and ket: the bra uses `L.T` (plain transpose)
  where the ket uses `U`. Separate spin-orbital and spatial versions.
- New AAT methods sit beside `compute_SO_aats` / `compute_spatial_aats`, which stay
  as the reference the new route must reproduce.

### TO-DO

- [ ] Guard against a small `|U_qq|` (no row swapping in the LU). Deferred by the
      user: the same failure (orbitals swapping order between displaced points)
      also affects the phase correction, so handle both together later.

## 2026-11-09 -- Python 3.10 dropped

CI on Python 3.10 (Ubuntu and macOS) failed at `import psi4` from 2026-10-18 on:
`undefined symbol: _ZN7einsums13random_engineE`. conda-forge rebuilt Psi4 against
`einsums` 1.1.6 on 2026-10-11 for Python 3.11+ only; the last 3.10 Psi4 build
(2026-08-08) was built against 1.1.5 but allows `<1.2`, so it gets 1.1.6 and fails.
Python 3.10 reached end of life in October 2026 (PEP 619). Minimum is now 3.11, on
branch `ci/drop-python-3.10`.

### TO-DO

- [ ] Optional: report the loose `einsums >=1.1.5,<1.2` pin on the old Psi4 3.10
      build to conda-forge's psi4 feedstock.

## 2026-09-10 -- Factored Lambda equations implemented

Both CCSD Lambda residuals now run in their factored form in `cc_wfn.py`, 11
contractions apiece behind eight intermediates, down from 45 singles terms and 32
doubles representatives. `_solve_lambda_SO` builds the six t-only intermediates
once before the iteration; only `G_om` and `G_ge` depend on Lambda and are rebuilt
each cycle. Same amplitudes as before to 10 digits, and faster
(H2O/6-31G* CCSD+Lambda: 3.22 s -> 2.33 s, T iteration unchanged in both).

- Derivation: `~/Documents/Notes/ccsd_derivation/main.tex` (content in `theory.tex`).
- Verification of the document: `~/Documents/Notes/ccsd_derivation/verify/`.
- Verification of the code: `test_028_CCSD_Lambda_SO.py`, which now carries the
  generated unfactored residuals as `_generated_lambda_singles` /
  `_generated_lambda_doubles` and compares elementwise on random complex tensors.
- Summary of the intermediates and which are shared: see the CCSD section of
  `CLAUDE.md`.

The T-side factored implementation was checked against the document's raw
Eqs. `ccsd_t1` / `ccsd_t2` on random complex tensors and matches; no change was
needed there.

Ten mutations of the Lambda layer (permutation-vs-factor-2, bra-ket inversions,
dropped prefactors, wrong swap axes, stale G dressing) were all killed by
`test_028`.

### TO-DO

- [ ] **Open question: naming the merged G.** Both G terms in the doubles read
      `G - t1*l1`, so the obvious move is to fold that into a redefined `G`. It is
      valid but not worth it: substituting the augmented `G` into the singles leaves
      `sum <oi||ga> t_o^e t_m^g l_m^e` at twice the size of the single `W~_eima`
      term available to absorb it, and both G terms want that same term, so the
      merge adds terms rather than removing any. Kept as an explicit group
      (`G_oo_dressed`, `G_vv_dressed`).
- [ ] Minor, document only: most singles intermediates in `theory.tex` carry no
      `\label`, so they cannot be cross-referenced. Add labels if the document grows
      references to them.

### Next

- CCSD-level AATs by finite difference, which is what the Lambda amplitudes are for.

### Not doing

- Spin-adapted CCSD -- still downstream of the AATs, unchanged.
- `aats.py` normalisation `N = 1/sqrt(t0^2 + <t1|t1> + (1/4)<t2|t2>)` is CI-style
  intermediate normalisation and does **not** apply to CC. The FD AAT code will need
  a CC-specific branch. See the CCSD section of `CLAUDE.md`.
