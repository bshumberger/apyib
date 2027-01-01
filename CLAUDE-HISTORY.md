# CLAUDE-HISTORY.md

Code changes made with Claude. Newest first; dates absolute.

## 2027-01-01 18:45 -- One shared AO-to-MO two-electron transform (branch `refactor/shared-eri-transform`, from main, commit 5828c94)

- utils.compute_ERI_MO(ERI_AO, C) is the one AO-to-MO transform and returns <pq|rs> (was (pr|qs), with
  (parameters, wfn, C_list)). The orbitals are passed explicitly: all of them in
  AnalyticDerivative._setup_mo_basis, the active slice in the wavefunctions. Names kept (user's decision: clean code
  over old outside scripts; the new arguments make any old-style call fail at once).
- utils.compute_ERI_SO(ERI_MO) takes and returns <pq|rs>; the spin rule pairs (p,r) and (q,s), the indices of one
  electron each (was (p,q) and (r,s), the chemist pairs). compute_F_SO(F_MO). Both drop their unused wfn argument.
- The four-step transform in _setup_mo_basis and the nine hand swaps (pr|qs) -> <pq|rs> (ci_wfn 4, mp2_wfn 2, cc_wfn 1,
  _setup_mo_basis 1, test_028 1) removed. Psi4's derivative integrals (analytic_base, skeleton ERI) keep their swap.
- test_039_eri_transform.py: 8 tests. Every MP2/CID/CISD energy and amplitude (spatial and SO), CCSD with Lambda
  (frozen core on and off), the CISD AAT and the RHF Hessian are bit-for-bit identical to main (H2O/STO-3G).
  Mutations 9/9 caught; restored from copies.
- freq.py and vcd.py: their unused imports of compute_F_SO and compute_ERI_SO removed (user's request).

## 2027-01-01 16:42 -- Clean Psi4's scratch files before every test (branch `fix/psi4-scratch-files`, from main, commit 33683a8)

- CI, macOS Python 3.12 only, since the fix/small-bugs merge: test_035 `test_against_psi4[H2O2-6-31G*]` failed inside
  Psi4's own SCF gradient. Reproduced locally by running test_030 and then that test in one process: PSIO_ERROR 18
  ("Incorrect block end address"), a stale Psi4 scratch file from test_030's Psi4 MP2 gradient. Which tests share an
  xdist worker depends on the split, which the new tests of fix/small-bugs changed.
- New apyib/tests/conftest.py: an autouse fixture runs psi4.core.clean() before every test. The failing pair passes
  with it (24 passed) and fails without it.
- Separately (not diagnosed, no log access): the ubuntu jobs of the feat/optional-fields PR run stayed in the test
  step for 45+ minutes, against 10-18 minutes before.

## 2027-01-01 15:47 -- Convergence criteria (branch `feat/convergence`, from `feat/optional-fields`, commit 334ef08)

- utils.py: `ConvergenceError(RuntimeError)` (solver, iterations, last change and threshold of each tested quantity;
  the message marks the criteria not met) and `get_correlated_convergence(parameters)`, returning
  `e_convergence_correlated` and `t_convergence`, each defaulting to e_convergence / d_convergence.
- Every iterative solver raises ConvergenceError at max_iterations when not converged, with one `converged` test
  shared by the stop and the raise: the SCF (was a RuntimeWarning), CID and CISD (spatial and SO), CCSD and its Lambda
  (were warnings), the analytic CID and CISD amplitude responses (only printed "Not converged."). The old failure
  checks of CISD, CCSD and Lambda tested t2 (l2) but not t1 (l1); one shared test makes that impossible.
- The correlated solvers and analytic responses use the correlated thresholds; the SCF keeps e/d_convergence.
  `t_convergence` is named for what is measured, the norm of the amplitude change between iterations (the user chose
  it over `r_convergence`, since the solvers do not test the residual).
- The changes are true norms, np.linalg.norm(t_old - t) = sqrt(sum |d|^2). Before, sqrt(sum d^2) without the absolute
  value: the same for real amplitudes, complex (parts able to cancel) in a magnetic field. `rms_*` renamed `norm_delta_*`
  (they were never root-mean-squares); the SCF's density change likewise (`norm_delta_D`).
- config.py: the two keys as optional, default None.
- test_038_convergence.py: 15 tests. Unreachable thresholds are exactly 0 (a change can reach exactly zero in floating
  point, as the CID energy change does). No natural run has t2 converged with t1 not (H2O CISD: t1 change / t2
  change stays near 0.7), so the missed-singles case is covered by the shared test and the reported t1.
  Mutations 12/12 caught; restored from copies.

## 2027-01-01 15:29 -- Optional fields (branch `feat/optional-fields`, from `fix/small-bugs`, commit e68d04d)

- The fields F_el, F_mag, F_mom are optional, like P_nuc: left out, or None, is no field. New
  `perturbations.get_field(parameters, key)` returns the field as a 3-vector (zeros when absent or None; raises for
  a non-field key or a wrong shape) and `perturbations.FIELD_PARAMETERS` names the three fields.
- hamiltonian.py reads the three fields through it (the E_nuc -mu^n.F, -F.mu, -B.mu_mag, -i A.nabla and -m^n.B
  terms); utils.py's Psi4 reference run too. fin_diff.displace starts a field step from zero when the field is
  absent, as it does for P_nuc.
- analytic_base.py: the zero-field check reads the fields through get_field (a None field used to raise, since
  np.asarray(None) != 0 is true); its local FIELD_PARAMETERS (which also held P_nuc) is gone, P_nuc checked apart.
- config.py: F_el and F_mag no longer required; the three fields default to None. Note: nothing in the package
  calls `validate_parameters` today.
- test_037_optional_fields.py: 11 tests. Mutations 9/9 caught (the vector-potential sign by test_032/033, not by
  the three suites run first); restored from copies. Existing test parameter dicts left with explicit zeros.

## 2027-01-01 15:14 -- Three small bugs (branch `fix/small-bugs`, commit 65b0f1a)

- freq.py: `compute_freq_from_input` tested `if PS == None:`, a name removed earlier, so every call without a
  momentum Hessian raised NameError; now `if momentum_Hessian is None:`. New test_036: H2O2/STO-3G frequencies
  (moldict geometry, an RHF minimum) against Psi4's harmonic frequencies, 2e-6 cm^-1.
- hf_wfn.py: the two `parameters.get('P_nuc', None) != None` checks raised for a numpy array; now `is not None`.
  test_031: list and array momentum give the same SCF energy, zero and nonzero.
- perturbations.compute_magnetic_gauge_origin raises ValueError for a gauge origin given without the distributed
  origin (it was silently ignored); hamiltonian.py calls it whether or not a field is on. test_029: the rule and the
  Hamiltonian raise for no setting, 'common-origin' and 'GIAO'; the old assertion that the origin is ignored is gone.
- Mutations 5/5 caught (each fix undone in turn); restored from copies.

## 2027-01-01 12:14 -- Orbital response branches on the response, raises for GIAOs (branch `analytic-cphf`, commit ec3f47e)

- analytic_base.py `_fill_orbital_response` takes the `OrbitalResponse` in place of the bare `imaginary` flag and
  branches on its cases: occupied-virtual orthonormality (real basis independent / real basis dependent / imaginary
  basis independent), dependent pairs and non-canonical blocks (basis dependent or not). It no longer lets
  `S_alpha is None` stand in for "real, basis dependent": it raises ValueError for a mismatched S_alpha and
  NotImplementedError for an imaginary basis-dependent response (GIAOs), where each real-form expression would be
  silently wrong. The overlap terms name the orbital Hessian they need, A'.
- `_fock_derivative` raises NotImplementedError for GIAOs too, and adds its overlap term only in the basis-dependent
  branch. `_eri_derivative` left unchanged: its formula holds for any U, GIAOs included.
- test_032: `test_builders_raise_at_the_point_of_the_mistake`. Mutations 5/5 caught; restored from a copy.
- No numbers changed: suites 014/018-035 (not slow), 288 passed, 7 skipped (existing skip marks).

## 2027-01-01 12:00 -- Analytic RHF energy first derivatives (branch `analytic-cphf`, commit ec3f47e)

- New `analytic_gradient.py`: `EnergyGradient(AnalyticDerivative).compute_gradient(derivative)` for any
  one-parameter EnergyDerivative, from the notes' first-derivative section (eq:dE_general; eq:dE_imaginary for the
  magnetic field, vector potential and nuclear momentum, which return only the nuclear part).
  `_nuclear_first_derivative`: Psi4's nuclear repulsion gradient; -sum Z_A R_A for the electric field; zero otherwise.
- `perturbations.DIPOLE_MOMENT` = EnergyDerivative('dipole moment', ('F_el',), sign=-1).
- analytic_base.py: `FIELD_PARAMETERS` and the zero-field and GIAO checks moved here from analytic_hessian.py as
  `_check_zero_field_and_momentum` and `_check_no_giao`; `_skeleton_energy_derivative` is the skeleton part shared by
  the first and second derivatives, with both equations written above it (user's choice). EnergyHessian uses all
  three; its numbers and raises are unchanged (same order of checks).
- test_035_energy_gradient.py: 16 tests. Nuclear gradient and dipole vs Psi4 (H2O/STO-3G 4e-14 and 2e-13;
  H2O2/6-31G*), vs finite difference (dipole 8.6e-9); nuclear parts by hand; imaginary gradients.
  Mutations 12/12 caught (run against test_035 + test_034); files restored from copies.
- Suites 014/018-035 (not slow): 286 passed, 7 skipped (existing skip marks).

## 2027-01-01 11:24 -- H2O2 canonical test in test_033 (branch `analytic-cphf`, commit 6ba8940)

- `test_h2o2_canonical_matches_finite_difference`: CID and CISD, AAT and VG APT, H2O2/STO-3G (moldict), canonical
  orbitals, full normalization, against the `spatial_LU` finite difference at a step of 1e-6 for both perturbations
  (Shumberger et al., CISD analytic AAT paper). Tolerance 1e-6, as the H2O tests; agreement ~3e-8.
- `_finite_difference_tensor` takes `step` (default 0.0001) and `route` (default 'spatial'); existing tests unchanged.
- Mutation: the canonical doubles-normalization U^F_ac term with its sign flipped fails all four new tests (the 56
  H2O tests pass, confirming the gap). analytic_tensors.py restored from a copy. test_033: 79 passed.

## 2026-12-31 22:03 -- Readability pass, analytic_tensors.py; literature citations (branch `analytic-cphf`, commit 6ba8940)

- perturbations.py and the AnalyticTensor Notes: citations of the lgoi_hf_vcd manuscript replaced by Amos, Jalkanen,
  and Stephens, J. Phys. Chem. 92, 5571 (1988), Eqs. 3 (nuclear APT), 14 (VG APT, -2 i e hbar / m), 15 (AAT and its
  nuclear term), with Stephens 1985 for the AAT.
- The nuclear response enters every overlap term only as Ubar^R_pq = U^R_pq + <phi_q^R|phi_p>; compute_tensor now
  builds it once per displacement and the overlap routines take `Ubar_R` in place of `U_R, half_S`.
- Each overlap block returns one chain per orbital choice under a pseudo-equation (summed indices, t~ = 2t - t
  swapped); `t2_tilde`, `dt2_dR_tilde`, `dt2_dF_tilde` named once; TPD markers kept on their terms.
  The 86 pseudo-equation terms checked against the contractions by script (sign, factor, subscripts, quantities;
  planted slips caught).
- Docstrings fixed: Psi4's 'LEFT' half-derivative overlap is <d p/dR|q>, derivative on the bra (checked against a
  finite difference of the mixed overlap, 3e-12); analytic_base and analytic_tensors said <p|d q/dR>. Numbers
  unchanged -- the code always used it correctly. `__init__` docstring removed (dunder).
- Analytic suites 014/018-022/024-026/032-034: 207 passed, 1 skipped. Mutations 14/16 caught; the two misses:
  doubles-normalization canonical U^F_ac term is zero for H2O by symmetry (2e-3 for H2O2; test_033 compares H2O
  only -- test gap, see CLAUDE-CURRENT); singles-singles TPD term t_kc U^F_fc Ubar^R_ik t_if vanishes identically
  (symmetric t U^F t^T against antisymmetric Ubar^R_oo), so no test can see it.

## 2026-12-31 21:31 -- Readability pass, CPHF side of analytic_base.py (branch `analytic-cphf`, commit 6ba8940)

- `_build_cphf_kernel` renamed `_build_orbital_hessian`; its result (`kernel`, `kernel_R`, `kernel_F`) is
  `orbital_hessian` everywhere (analytic_base, analytic_hessian, analytic_tensors, test_032), and `G` is `G_inverse`.
- The stored A is now in the notes' index order, A[p, q, r, s] = A'_pqrs or A''_pqrs, each written out unsimplified
  in one expression; every `A.swapaxes(1, 2)` is gone. G_abij = (eps_b - eps_j) delta delta + A_abij is built
  from the orbital energies and inverted as a matrix with rows (a, i), columns (b, j).
- `_solve_cphf`: B_ai in the boxed unsimplified form, S^alpha_jk (2<ak|ij> - <ak|ji>), rather than the
  real-symmetric (1/2) S A' form. The dependent-pair fill, `_fock_derivative` and `_eri_derivative` each give one
  expression per equation with the pseudo-equation above; skeleton branches carry their F^alpha equation.
- No Sphinx roles in the class docstring; `__init__` docstring removed (dunder). Notes citations removed from
  perturbations.py (OrbitalResponse Notes) and test_032.
- Analytic suites 014/018-022/024-026/032-034: 207 passed, 1 skipped (unchanged). Mutations 16/16 caught.

## 2026-12-31 -- Readability pass, analytic_hessian.py (branch `analytic-cphf`, commit 6ba8940; previous state a761458)

- The coupling `J` (built from `coulomb`, `exchange_ji`, `exchange_qi`) is now the orbital Hessian `A`, written as the
  unsimplified A' / A'' in one expression each; `coupled_y` is `A_U_y` (sum_qj A_pqij U^y_qj).
- Pseudo-equation comments above each computation; `_second_derivative_element` returns one chain in the order of
  the boxed formula; `_first_order_response` builds F and S from one list of skeletons and solves once (and
  `compute_hessian` reuses the response when both perturbations are the same); `_nuclear_second_derivative` gives
  each pair its own commented equation.
- No references to the user's notes in code (user, 2026-12-31): removed from analytic_hessian.py and test_034.
- test_034, test_014, test_022 and test_030's momentum test pass; mutations 16/16 caught.

## 2026-12-30 20:04 -- Stage H: imaginary and mixed pairs in EnergyHessian (branch `analytic-cphf`, commit a761458)

- `analytic_hessian.py`: every perturbation of `ORBITAL_RESPONSE` accepted. The element formula moved into
  `_second_derivative_element` (general_hessian_theory.tex eq:d2E_real / eq:d2E_imaginary); an imaginary pair uses
  J = <pq|ji> - <pj|qi> (comment fixed: the code always computed <pj|qi>). A real and an imaginary perturbation return
  the nuclear part only (eq:d2E_real_imaginary). `OMITTED_SKELETON_PAIRS` raises for H,H; A,A; H,A; P,A; GIAO raises.
  `_first_order_response` makes P_nuc per atom and passes the gauge origin for F_mag. `_nuclear_second_derivative`
  adds P,P (1/M) and P,H (-Z/(2M) eps (R - R_O)), zero for every other pair.
- Removed `ps_analytic_hessian.py` (user decision) and its import; test_030 `test_momentum_Hessian` compares with
  `EnergyHessian`.
- test_034: element formula against eq:d2E_general in complex arithmetic (real and GIAO-like imaginary), phase-space
  AAT and momentum Hessian against finite difference (including a large-step check of the electronic part and a
  shifted gauge origin), orbital choice and frozen core, nuclear terms by hand, the real-imaginary pairs being zero
  and their electronic terms cancelling with the code's own responses, the raises. Mutations 11/11 caught (the gauge
  origin one after the shifted-origin test was added).
- 2026-12-31: the MO-basis bundle `m` renamed `mo_basis_bundle` in analytic_base, analytic_hessian, analytic_tensors,
  test_032 and test_034 (user); docstrings giving its type as the nonexistent `MOBasis` now say
  `types.SimpleNamespace`. Analytic tests 014/018-022/024-026/032-034: 207 passed. eta in `_second_derivative_element`
  written as in the notes, eta_ii = 2 sum_p (U^x_ip U^y_ip - S^x_ip S^y_ip), in place of the full occupied matrix
  whose off-diagonal was unused (user); test_034 passes, mutations 6/6 caught.

## 2026-12-22 14:41 -- Stage G: EnergyHessian (branch `analytic-cphf`)

- `analytic_hessian.py` rewritten: `EnergyHessian(AnalyticDerivative).compute_hessian(derivative, orbitals)` takes an
  `EnergyDerivative` (two real keys from 'geom', 'F_el', and the sign), one formula (from the former
  `compute_RHF_Hessian_opt`) for every pair, triangle for x = y, full tensor otherwise; `_first_order_response`,
  `_skeleton_second_derivatives` (occupied block only), `_nuclear_second_derivative` (repulsion, -Z delta, 0). The
  coupling integrals are contracted with each response once. Raises for imaginary keys (stage H) and nonzero fields.
- Removed `compute_RHF_Hessian`, `compute_RHF_Hessian_opt` (frozen-core crash fixed by using the full MO integrals),
  and `analytic_apts.py`; `__init__`, README, CLAUDE.md, getting_started moved over.
- `analytic_base`: `DEGENERACY_THRESHOLD = 1e-5` and `_check_dependent_pair_gaps`, called by `_solve_cphf` whenever
  dependent pairs are solved (user chose raising over dropping the canonical route).
- Tests: 014/022/023/033 moved; test_022 canonical NH3 LG and VG tests now check the raise; test_032 adds the
  degenerate-pair raise; new test_034. All recorded Hessians and LG APTs reproduced (non-canonical 5e-14, canonical
  H2O2 1e-9). Mutations 22/23 caught; the survivor skips work only (atom-level triangle).

## 2026-12-21 19:29 -- Stage F: CISD in AnalyticTensor (branch `analytic-cphf`)

- `analytic_tensors.py`: `METHODS` adds 'CISD'; `CorrelatedReference` gains `t1`, `D_ia`; `_cisd_amplitude_response`,
  `_singles_hamiltonian_product`, `_singles_doubles_coupling`; `_cid_densities` generalized to `_ci_densities`;
  `_normalization_derivative(t1, dt1_dR, t2, dt2_dR)`; singles blocks `_singles_reference_overlap`,
  `_reference_singles_overlap`, `_singles_singles_overlap`, `_doubles_singles_overlap`, `_singles_doubles_overlap`,
  `_singles_normalization_overlap` (generated term for term from the old routine, TPD comments kept); the
  unsupported-method error no longer points at the old modules.
- Removed `analytic_aats.compute_CISD_AATs`, `analytic_apts.compute_CISD_APTs_VG` and unused imports in
  `analytic_apts.py`. `analytic_aats.py` deleted (user decision) with its import in `__init__.py`.
- Tests 021/026 call `AnalyticTensor`; test_033 parametrized over CISD too; the no-DIIS test covers CID and CISD.
- `docs/getting_started.rst` example uses `AnalyticTensor` and passes `I, J` to vcd (stale since stage C);
  `docs/developer_notes.md` notes that its CISD cross-check was written for the removed routine.

## 2026-12-21 18:44 -- Stage E: CID in AnalyticTensor, block layout (branch `analytic-cphf`)

- `analytic_tensors.py`: `METHODS` adds 'CID'; new `CorrelatedReference` dataclass; `_correlated_reference`,
  `_amplitude_response` (MP2 direct, CID via `_cid_amplitude_response`), `_doubles_hamiltonian_product`,
  `_cid_densities`; overlap blocks `_doubles_doubles_overlap` and `_doubles_normalization_overlap` replace
  `_mp2_overlap`; `_mp2_normalization_derivative` renamed `_normalization_derivative`.
- Removed `analytic_aats.compute_CID_AATs`, `analytic_apts.compute_CID_APTs_VG`.
- Tests 020/025 call `AnalyticTensor`; test_033 parametrized over RHF, MP2, CID; its raise now uses CISD;
  `test_ci_response_converges_without_diis` (then `test_cid_...`) added (an update with the wrong sign survives with DIIS on).

## 2026-12-21 17:48 -- Stage D: MP2 in AnalyticTensor (branch `analytic-cphf`)

- `analytic_tensors.py`: `METHODS = ('RHF', 'MP2')`; `compute_tensor` loops over atoms, building the field response
  once (common origin) or per atom (distributed origin) through `_field_response`; MP2 pieces in
  `_mp2_amplitude_response`, `_mp2_normalization_derivative`, `_mp2_overlap` (canonical and non-canonical lists
  copied term for term); the determinant term in `_reference_overlap`.
- Removed `analytic_aats.compute_MP2_AATs`, `analytic_apts.compute_MP2_APTs_VG` and their `mp2_wfn` imports.
- Tests 019/024 call `AnalyticTensor` (VG compared as electronic + nuclear); test_033 parametrized over RHF and MP2.

## 2026-12-21 17:34 -- Finite-difference nuclear AAT measured from the gauge origin (branch `analytic-cphf`)

- `perturbations.compute_magnetic_gauge_origin(parameters)`: new; the gauge origin rule in one place.
- `fin_diff_tensors.FiniteDifferenceTensor`: stores `gauge_origin`; `compute_nuclear_term` passes `geom - gauge_origin`.
- `hamiltonian.py`: the -m^n . B term uses the new function (same rule as before).
- Tests: `test_029::test_magnetic_gauge_origin`; `test_033::test_distributed_origin_matches_finite_difference` now
  checks the finite-difference nuclear part against 1/4 eps (R - R_A) Z written out by hand. Mutations 5/5.

## 2026-12-21 -- Nuclear magnetic moment in E_nuc (branch `analytic-cphf`, user-approved)

- `hamiltonian.py`: with `P_nuc` and `F_mag` set, `E_nuc -= m^n . B`, m^n = sum_A Z_A/(2 M_A) (R_A - R_O) x P_A, R_O
  the magnetic gauge origin.
- `test_031`: `test_nuclear_magnetic_moment_energy` (hand value, either perturbation alone, origin on the atom).
- `test_030`: `test_ps_AAT` expects the recorded electronic values plus the derived Z/(2M) eps R.

## 2026-12-21 15:02 -- Stage C: AnalyticTensor for RHF (branch `analytic-cphf`)

- New `analytic_tensors.py`: `AnalyticTensor(parameters, perturbation)`, `compute_tensor(normalization, orbitals,
  gauge)` returning `(electronic, nuclear)`; distributed origin solves the magnetic response once per atom and has
  zero nuclear part; raises for VG APT + distributed origin, unknown gauge/normalization, non-RHF methods.
- Removed `compute_RHF_AATs`, `compute_RHF_DO_AATs` (analytic_aats.py) and `compute_RHF_APTs_VG` (analytic_apts.py).
- `vcd.py`: `compute_distributed_origin_term(geom, APT)`; both routines take `AAT_electronic, AAT_nuclear`;
  `compute_vcd_from_input` takes `gauge`.
- Tests 018, 022, 023 moved onto `AnalyticTensor` (same expected values); new `test_033_analytic_tensors.py`.
- README and CLAUDE.md examples updated.

## 2026-12-21 14:10 -- Stage B: shared response builders, physical signs (branch `analytic-cphf`)

- `analytic_base.py`: `_skeleton_derivatives(m, key, atom=None, origin=None)` returns F, and for `geom` also h, S,
  ERI (<pq|rs>) and the half-derivative overlap; `_fock_derivative(m, kernel, U, F_alpha, S_alpha=None)` and
  `_eri_derivative(m, kernel, U, ERI_alpha=None)` give the total first derivatives. All raise on misuse.
- `analytic_aats.py`, `analytic_apts.py`, `analytic_hessian.py`: copied integral/Fock/ERI blocks replaced by the
  builders; nuclear responses per atom. LG APT rewritten as -d2E/dR dE with dH/dE = -mu; VG APTs return
  `2 * APT + N`. Unused unpacked names trimmed.
- `test_032_cphf.py`: builder tests (field operators vs hamiltonian.py, nuclear skeleton vs Psi4, Fock and ERI
  derivatives vs complex formulas, raises); test helper renamed `_total_fock_derivative`.

## 2026-12-21 -- Stage A: one CPHF solver (branch `analytic-cphf`)

- `perturbations.py`: `OrbitalResponse` (`name`, `imaginary`, `basis_dependent`) and `ORBITAL_RESPONSE`, keyed like
  `PERTURBED_PARAMETERS`: geom real/basis dependent; F_el real; F_mag, F_mom, P_nuc imaginary; none of the fields
  basis dependent.
- `analytic_base.py`: `_cphf_fill_U` -> `_fill_orbital_response`; `_build_cphf_A(ERI, F, ..., sign)` ->
  `_build_cphf_kernel(m, response)` (A' or A'' cached per MO basis by kind); `_solve_cphf(m, kernel, F_alpha_all,
  S_alpha_all=None, orbitals, num_processes)` builds B itself (-F^alpha + S eps + (1/2) S A') and derives the
  occupied-virtual relation, dependent-pair sign and diagonal from the response. Raises on basis dependence
  mismatched with S_alpha_all, on imaginary + basis dependent (GIAO; terms not derived), on complex C.
- `analytic_aats.py`, `analytic_apts.py`, `analytic_hessian.py`: all 20 solves moved onto it, including the six inline
  ones (CID AAT nuclear/magnetic, RHF DO AAT nuclear/magnetic, CID VG APT nuclear/momentum). Magnetic F^alpha passed as
  -mu_mag = +L/2 = Im dH/dB. Electric (LG) and vector potential pass the negative of dH/d alpha (commented at each
  site), as the old code did; tensor contractions compensate.
- Oracle (`$CLAUDE_JOB_DIR/tmp/stageA/oracle.py`): 140 quantities (every analytic routine, H2O and H2O2/STO-3G, frozen
  core on/off, canonical/non-canonical, both normalizations) unchanged to 2.3e-13, except the canonical optimized
  Hessian on H2O2 at 5.8e-11; the old code's two Hessians already differ by 7.4e-11 there (orbital gap 7.9e-4).
- New `test_032_cphf.py` (17 tests). Mutation: 17 of 17 caught (after adding the diagonal-Fock check; orthonormality
  alone missed the dependent-pair sign because F^alpha is symmetric).
- Analytic tests 014, 018-022, 024-026, 030: 88 passed, 1 skipped.

## 2026-12-21 -- Displaced-state energies keep their type (branch `consolidate-fd-tensors`)

- `fin_diff.compute_displaced_states`: energies collected in lists and returned as `np.array(E)` instead of filling a
  preallocated real array. Real calculations give float64, complex ones complex128 (Im kept).
- test_030: `test_displaced_states_gradient` asserts float64; new `test_displaced_states_magnetic_field` (RHF, field
  steps) asserts complex128, |Im E| < 1e-12 (Hermitian Hamiltonian), E(+H) = E(-H) (time reversal), complex orbitals.
  Mutation: the old real array and a forced complex type are each caught.
- Measured: H2O/STO-3G in a 1e-3 field, Im E is 1e-20 to 4e-20 for RHF, MP2, CID.
- User's script `apyib_input.py` (outside the repo): +M/2 conversion, `M_PS = I_PS + J`, and the three removed calls
  replaced by `compute_energy_derivative`.

## 2026-12-18 17:00 -- Gamma sign fixed (branch `consolidate-fd-tensors`)

- `integrals.py`: removed the Theta p and Theta L transposes ("to match Titouan") in `compute_phase_space_coupling`;
  docstring note now states the sign and the sum rules.
- test_030: `ps_AAT_ref` and `ps_DO_AAT_ref` negated (recomputation gave exactly the negatives, new + old = 0.0).
- test_031: translation sum rule no longer xfail; added `test_rotation_sum_rule`. Mutation: Gamma' transposes back
  caught by both rules and the AAT reference; Gamma'' transposes back caught only by the rotation rule and the AAT.
- Evidence: Tao 2025 Eqs. 30, 33; Duston 2024 Eqs. 84-90; Stephens 1985 Eqs. 17, 29, 43; Stephens 1987 Eqs. 8, 9, 26.
  Paper-sign Gamma x (+M/2) matches the analytic RHF AAT in sign 10/10 (common and distributed origin, H2O/STO-3G).

## 2026-12-18 14:30 -- Nuclear momentum as a Hamiltonian perturbation (branch `consolidate-fd-tensors`)

- `integrals.py`: added `compute_nuclear_masses`, `PhaseSpaceCoupling`, `compute_phase_space_coupling` (the former
  basis-free block of `Hamiltonian.__init__`, moved verbatim apart from local names; Theta p / Theta L transposes kept).
- `hamiltonian.py`: phase-space block replaced by the `P_nuc` perturbation (`phase_space_coupling`, `T_nuc`). AO formulation archived to `attic/phase_space_atomic_orbital.py`.
- `ps_analytic_hessian.py`: computes `phase_space_coupling` itself (`self.H.G`, `.zeta_tilde`, `.M` replaced).
- `freq.py`: phase-space branch keyed on `momentum_Hessian is not None`. `config.py`: removed `hamiltonian`,
  `ps_formulation`, `ps_ao_locality_factor(w)`. `fin_diff.displace`: dropped the phase-space check for `P_nuc`.
- Tests: test_030 phase-space tests moved to basis-free Gamma with recorded references and the analytic momentum
  Hessian; new test_031 (8 tests, one strict xfail for the Eq. 30 sum rule).
- Oracle (H2O/STO-3G, grid 302/75): Gamma, Gamma', Gamma'', Gamma_tilde, zeta_tilde, masses, V(P), T_nuc, E(P),
  ps AAT, ps DO AAT identical to 0.0; E(P=0) 3.3e-13 and momentum Hessian 1.6e-7 (SCF convergence noise, since P = 0
  no longer adds a zero complex term).
- Incident: an interrupted probe earlier this session had uncommented the Gamma^2 line in `hamiltonian.py` and not
  restored it; found during this work, restored from my pre-edit copy (verified equal to HEAD) before the refactor.

## 2026-12-18 11:30 -- Energy derivatives as data (branch `consolidate-fd-tensors`)

- `perturbations.py`: `PERTURBED_PARAMETERS`, `PER_ATOM_PARAMETERS` moved here from `fin_diff.py`; added
  `EnergyDerivative(name, stepped_parameters, sign)` (validates keys, count, sign) and `NUCLEAR_GRADIENT`,
  `MAGNETIC_FIELD_GRADIENT`, `HESSIAN`, `LENGTH_GAUGE_APT`, `MOMENTUM_HESSIAN`, `PHASE_SPACE_AAT`.
- `fin_diff.py`: `compute_energy_derivative(parameters, derivative, steps, components, distributed_origin,
  num_processes, print_level)`; distributed origin raises without `magnetic_gauge_origin == 'distributed-origin'`,
  without `F_mag`, or without a per-atom first parameter. Removed the seven property methods; `finite_difference`
  keeps `__init__`, `compute_displaced_states`, `compute_displaced_wavefunctions` (dropped unused `molecule`, `geom`,
  `natom` attributes).
- `parallel.py`: removed `compute_parallel_hessian`, `compute_parallel_apt`.
- Tests: 009/010 use the driver; test_030 now 22 tests (adds displaced-states gradient, distributed-origin row order,
  error cases).

## 2026-12-18 10:30 -- General finite-difference energy-derivative driver (branch `consolidate-fd-tensors`)

- `fin_diff.py`: added `PERTURBED_PARAMETERS`, `count_components`, `displace`, `evaluate_displaced_energies`,
  `central_difference`, `compute_energy_derivative`, `_psi4_worker_init` (moved from `parallel.py`), and
  `finite_difference.compute_displaced_states`. `compute_Hessian`, `compute_APT`, `compute_momentum_Hessian`,
  `compute_ps_AAT`, `compute_ps_DO_AAT` now call the driver; the two gradients and
  `compute_displaced_wavefunctions` call `compute_displaced_states`. Signatures and returns unchanged.
- `parallel.py`: removed `_hessian_worker`, `_apt_worker`; `compute_parallel_hessian/apt` call the driver;
  `_displacement_worker(parameters, unperturbed_C, key, component, step)` uses `displace`.
- Fixed: `print_level` passed positionally into `energy`'s `return_H` by the phase-space AATs.
- New `test_030_fin_diff_energy_derivatives.py` (17 tests).
- Oracle: every function old vs new on H2O/STO-3G (serial and parallel) identical to 0.0. Mutation: 13/13 caught.

## 2026-12-18 -- Obsolete finite-difference attic scripts removed (branch `consolidate-fd-tensors`)

- Removed `attic/aats.py`, `attic/rotational_strength.py`, `attic/finite_difference.py`
  (2024 HF finite-difference AAT code, superseded by `fin_diff.py` / `fin_diff_tensors.py`).
  Kept `attic/analytic.py` (analytic; to be judged in stage two). Cleared untracked
  `__pycache__` files of the deleted modules.

## 2026-12-17 -- Finite-difference AAT / VG APT consolidation (branch `consolidate-fd-tensors`)

- Added `apyib/perturbations.py`, `apyib/fin_diff_tensors.py`, `apyib/tests/test_029_perturbations.py`.
- `fin_diff.py`: `compute_AAT`, `compute_VG_APT` -> `compute_displaced_wavefunctions(perturbation, ...)`
  returning `DisplacedWavefunctions`.
- `parallel.py`: two workers and drivers -> `_displacement_worker`, `compute_parallel_tensor`
  (returns electronic, nuclear).
- Removed `apyib/aats.py`, `apyib/vg_apts_fd.py`. Renames: `compute_{spatial,SO}_aats[_LU]` ->
  `compute_{spatial,SO}_element[_LU]`; `mag_*` -> `field_*`; `*_wfn` (MO coefficients) -> `*_C`;
  `dH` -> `dF`.
- `vcd.py`: both inline nuclear AAT loops -> `perturbations.compute_AAT_nuclear_term`.
- Tests 011-014 moved to the new API; LU tests gain a VG APT case; comments in 020/021/025/026.
- CLAUDE.md module table, VG APT section, test coverage; CHANGELOG Changed/Removed.

## 2026-12-17 -- RHF on the LU AAT routes (branch `lu`)

- `aats.py`: `__init__` builds `overlap_uu/up/un/pu/nu` for RHF too;
  `convert_SO_coefficients` and `convert_spatial_coefficients` fill empty doubles with
  zeros; new `spin_orbital_overlap`; `compute_SO_aats_LU` passes its eight overlaps
  through it.
- `test_011_AAT.py`: `test_lu_conversion_RHF_gives_occupied_determinant`,
  `test_spin_orbital_overlap`, `test_lu_aat_RHF_matches_determinant_routes`.

## 2026-12-17 -- LU AAT tests (branch `lu`)

- `test_011_AAT.py`: helpers `spatial_to_SO_amplitudes`, `brute_force_SO_overlap`,
  `random_closed_shell_amplitudes`, `_AAT_object`, `_spin_orbital_copy`, `_tensor`;
  tests `test_lu_conversion_identity_overlap`,
  `test_lu_conversion_matches_brute_force_overlap`,
  `test_lu_aat_matches_determinant_route`, `test_SO_lu_aat_matches_SO_determinant_route`
  (`slow`).
- Commits made today on `lu`: 70477da (spatial LU), 4511f56 (FD normalization per
  overlap side), 80df8b7 (analytic intermediate fix), 6c097ac (notes).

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
