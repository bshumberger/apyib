# CLAUDE-CURRENT.md

Current status and open items. Newest first; dates absolute.

## 2026-12-21 -- Stage two: analytic consolidation (branch `analytic-cphf`, from `consolidate-fd-tensors`)

Branch created from a903dc3; rebase onto main after the consolidate-fd-tensors PR merges.

### Decisions (user, 2026-12-21)

- AAT and VG APT routines become one routine per method, mirroring the finite difference:
  `AnalyticTensor(parameters, perturbation).compute_tensor(normalization, orbitals, gauge)`, returning electronic and
  nuclear parts separately (no nuclear term added inside, no electronic-only returns). `vcd.py` follows.
- Gauge is an option: `gauge='common-origin'` or `'distributed-origin'` (raises where it has no meaning, e.g. VG APT).
- CPHF character comes from a perturbation table in the style of `PERTURBED_PARAMETERS`: whether the perturbation is
  imaginary and whether it is basis dependent. No sign arguments at call sites. Every routine uses the shared solver
  (CID and the RHF DO AAT currently solve inline).
- Basis dependence is a flag, not a fixed property: a magnetic field with GIAOs (field-dependent orbitals) keeps the
  skeleton S/ERI-derivative terms, the common-gauge form drops them. Psi4 has no GIAO integrals, so that case raises
  until the integrals exist; the code must stay general enough for it.
- The general CPHF also covers the electric field and the phase-space nuclear momentum (analytic phase-space AATs).
- Hessians: measure time and memory of `compute_RHF_Hessian` and `compute_RHF_Hessian_opt`. Keep both only if each wins
  at something, renamed `compute_RHF_Hessian_time_optimized` / `compute_RHF_Hessian_memory_optimized`; otherwise drop
  the slower one.
- The attic is not touched.

### Stages

- [x] A. Perturbation table (imaginary, basis_dependent) and the general solver from the master CPHF equation
      (`~/Documents/Notes/general_hessian/general_hessian_theory.tex`, eq:cphf_general and its real/imaginary
      specializations); every solve moved onto it; oracle: tensors unchanged. Done 2026-12-21, uncommitted.
      Found along the way (not fixed, for the user):
      - (Fixed in B) The LG electric field and the vector potential fed CPHF the negative of dH/d alpha.
      - `compute_RHF_Hessian_opt` crashes with frozen core (its ERI covers active orbitals only, F shape 7 vs 6 on
        H2O/STO-3G). Untested; relevant to stage G.
- [x] Fixed (2027-01-01 15:14, branch `fix/small-bugs`, commit 65b0f1a; test_036): `freq.py:232` still tested `if PS == None:`, a name removed in d7453e0 (left behind when the
      first branch became `if momentum_Hessian is not None:`). Every Born-Oppenheimer call to
      `compute_freq_from_input` raises NameError. Fix: `if momentum_Hessian is None:` plus a test (none calls
      `compute_freq_from_input` today). Found running the phase-space VCD comparison.
- Phase-space VCD comparison (2026-12-21), saved in `~/Documents/Projects/phase_space_VCD/analytic_ps_aat/`
  (`ps_vcd.py`, results `.npz`, `run.log`; run from that folder for `sto3g_bse.gbs`). Analytic phase-space AAT from
  the stage-A solver, d2E/dP dB = 4 sum_ai u^P_ai f^B_ai (u^P from F^alpha = -Gamma/M, f^B = +(1/2)(L + eps R_O nabla)),
  vs finite difference: AAT to 4.5e-4 (CO) / 2.4e-4 (DO) of 0.92; interchanged form agrees to 1e-19. H2O2 HF/STO-3G
  PS-DO rotational strengths: analytic 23.103, -26.321, 10.746, -7.953, 0.321, 116.573 = Titouan's magnitudes to all
  digits, opposite sign; FD reproduces the user's `outdata_G1G2_AAT_biggrid_neggamma.log` PS-DO column. Input for
  stage H; the formula still goes into the notes first.
- [x] B. Shared response builders (`_skeleton_derivatives`, `_fock_derivative`, `_eri_derivative` in
      `analytic_base.py`) replace the copied nuclear/field blocks in every analytic routine; F^alpha is the physical
      dH/d alpha everywhere, so the compensating signs are gone (LG APT = -d2E/dR dE; VG APT = 2*APT + N). Oracle: all
      140 tensors unchanged (worst 5.8e-11, the known canonical optimized Hessian rounding). test_032: 38 tests, builder
      mutations 14/14 caught. Done 2026-12-21 14:10, uncommitted.
- [x] C. `analytic_tensors.AnalyticTensor(parameters, perturbation).compute_tensor(normalization, orbitals, gauge)`
      for RHF, returning electronic and nuclear parts; replaces `compute_RHF_AATs`, `compute_RHF_DO_AATs`,
      `compute_RHF_APTs_VG` (identical to 1e-16). `vcd.py` takes `AAT_electronic, AAT_nuclear` (and `gauge` in
      `compute_vcd_from_input`, applying Stephens 1987 Eq. 26); LGOI is common-origin only (Eq. 30, user-confirmed).
      test_033 (13 tests), mutations 13/13. Done 2026-12-21 15:02; committed with the -m^n . B term below.
- [x] 2026-12-21 17:34 (user-approved): `FiniteDifferenceTensor.compute_nuclear_term` now measures R from the gauge origin.
      The rule lives once in `perturbations.compute_magnetic_gauge_origin`, used by the tensor and by the -m^n . B
      term in hamiltonian.py. test_033 checks the finite-difference nuclear part with the origin on each atom against
      1/4 eps (R - R_A) Z by hand; test_029 checks the rule. Mutations 5/5.
- [x] Fixed (2027-01-01 15:14, branch `fix/small-bugs`, commit 65b0f1a; test_029): a `gauge_origin` without
      `magnetic_gauge_origin == 'distributed-origin'` now raises ValueError in `compute_magnetic_gauge_origin`, which the
      Hamiltonian calls whether or not a field is on.
- [x] Stage D (2026-12-21 17:48, committed): MP2 AAT and VG APT in `AnalyticTensor`, canonical and non-canonical term
      lists kept separate (user decision: no single list, no factored field intermediates); distributed origin for
      MP2, its field response rebuilt per atom inside the nuclear loop (roughly doubles the N^5 integral-derivative
      work). `compute_MP2_AATs` and `compute_MP2_APTs_VG` removed; tests 019/024 moved. Matches the removed routines
      to 4e-14 over 32 cases (H2O, H2O2 / STO-3G x canonical/non-canonical x frozen core x normalization). test_033
      extended (MP2 vs finite difference incl. intermediate normalization, MP2 distributed origin, exact origin shift
      for MP2). Mutations 14/14. print_level diagnostics of the old routines dropped.
- [x] Stage E (2026-12-21 18:44, committed): CID in `AnalyticTensor` on a block layout shared with MP2 (user decision:
      stages E and F separate; F adds the singles blocks to the same layout). `CorrelatedReference` holds the
      unperturbed wavefunction; `_amplitude_response` dispatches MP2 (direct) or CID (`_cid_amplitude_response`,
      iterative with DIIS, its three repeated coupling lists now one `_doubles_hamiltonian_product`); overlap
      blocks `_reference_overlap`, `_doubles_doubles_overlap`, `_doubles_normalization_overlap`. MP2's nuclear
      driver now uses the d<ab|ij> block like the field (equal for a real perturbation). Distributed origin for CID.
      Print-only code dropped (user-approved): print_level, the HF energy derivative, nuclear-repulsion gradient,
      total energy derivative. Matches the removed routines: CID to 6e-13, MP2 to 2e-13 (32 cases each).
      Mutations 14/14 meaningful; the flipped update (dt2 - residual / D_ijab) survived DIIS until `test_ci_response_converges_without_diis`
      was added. Dropping a density term survives by design (densities set only the starting guess).
- [x] Stage F (2026-12-21 19:29, committed): CISD in `AnalyticTensor`, original CISD overlap style kept (user: no move to
      a density-based AAT; keep the `# TPD Contributor - Remove` comments, those terms sum to zero in total and a
      density-based AAT will come later). Singles blocks generated term for term from the old routine: singles-
      reference, reference-singles, singles-singles, doubles-singles, singles-doubles, singles normalization.
      `_cisd_amplitude_response` shares `_doubles_hamiltonian_product` with CID and adds
      `_singles_hamiltonian_product` and `_singles_doubles_coupling`; `_ci_densities` (starting guess only) serves CID
      and CISD; `_normalization_derivative` takes the singles. Distributed origin for CISD. Matches the removed
      routines to 3e-13 (32 cases); MP2 and CID records unchanged. `compute_CISD_AATs`, `compute_CISD_APTs_VG`
      removed; tests 021/026 moved; test_033 covers CISD. Mutations: 16 of 16 that can change the result caught
      (including one TPD-marked term on its own, so those terms are individually nonzero). Missed, and unable to
      change it: the singles driver df_ai, the f_ov c2 coupling, and 2 t1 df_ov in the projected energy derivative,
      all multiplied by occupied-virtual Fock blocks that vanish (F_ov to 1e-13 by SCF convergence, df_ov exactly by
      the CPHF equations), plus a density term (starting guess only).
- [x] 2026-12-21 20:11 (user decision): `analytic_aats.py` deleted with its import in `__init__.py`; it held only an empty
      class after stage F.
- [x] (done in stage G, 2026-12-22: `EnergyHessian` with LENGTH_GAUGE_APT) TO-DO (user, 2026-12-21): the length-gauge APT, the only routine left in `analytic_apts.py`
      (`compute_RHF_APTs_LG`), is a second energy derivative (-d2E/dR dF) and should be computed by a general energy
      Hessian code alongside the nuclear Hessian, rather than by its own routine. Not started.
- [x] 2026-12-21 (user-approved): `E_nuc` gains -m^n . B, m^n = sum_A Z_A/(2 M_A) (R_A - R_O) x P_A (Duston 2024,
      Eq. 49), when both `P_nuc` and `F_mag` are set. The finite-difference PHASE_SPACE_AAT now includes Duston's nuclear
      part Z/(2M) eps R (Eq. 58); times +M/2 that is Stephens's J. Distributed origin: zero. Tests in 031 (by hand) and
      030 (recorded electronic + derived nuclear); mutations 5/5. Uncommitted.
      **Consequence:** scripts that add J to the +M/2-converted finite-difference phase-space AAT now count it twice:
      `~/Documents/Projects/phase_space_VCD/initial_hf_testing/apyib_input.py` (`M_PS = I_PS + J`) and
      `analytic_ps_aat/ps_vcd.py`. Fixed 2026-12-21 at the user's request: `apyib_input.py` uses `M_PS = I_PS` and
      `AnalyticTensor` for the BO AATs; `ps_vcd.py` adds J to the analytic phase-space AAT only. Not rerun.
- Decision (user, 2026-12-21): the nuclear-part partition stays as is. Energy-derivative routines carry it in the
  differenced total energy (E_nuc, T_nuc); the overlap tensors (AAT, VG APT) take it from exact formulas and return it
  separately. No vector-potential nuclear term in the regular Hamiltonian (P = 0 there, so it would vanish).
- [ ] Open (2026-12-21): no nuclear counterpart for the vector potential. The nuclei would get -sum_A Z_A/M_A A . P_A,
      bilinear in P and A; only a phase-space VG APT (mixed P-A derivative) would see it. Add it if one is built.
- [ ] TO-DO (2026-12-21): user scripts outside the repo that call `compute_RHF_AATs` / `compute_RHF_APTs_VG` or
      `vcd.compute_vcd_from_input(Hessian, APT, I)` need the new calls (`AnalyticTensor`, and `I, J`).
- [x] D-F. MP2, CID, CISD onto `AnalyticTensor`. (Marked 2027-01-01 18:16: done, merged in #17.)
- [x] G. LG APT and the Hessians (measure, then rename or drop). Committed 2026-12-22.
      2026-12-22 measurement (non-canonical, no frozen core, OMP 4 threads, each run its own process; script in the
      job tmp dir `stageG/measure_hessian.py`). Time, numpy-tracked peak, whole-process peak:
        H2O/STO-3G        plain   0.70 s,   0.4 MiB,   96 MiB | opt   0.52 s,    0.5 MiB,   96 MiB
        H2O2/STO-3G       plain   2.57 s,   0.9 MiB,  100 MiB | opt   1.90 s,    3.0 MiB,  100 MiB
        H2O/6-31G*        plain   4.10 s,   3.2 MiB,  155 MiB | opt   3.16 s,   17.3 MiB,  148 MiB
        H2O2/6-31G*       plain  46.6 s,   31.8 MiB,  475 MiB | opt  35.3 s,   175 MiB,   384 MiB
        H2O2/aug-cc-pVDZ  plain 668.5 s,  390 MiB,  4019 MiB | opt 530.5 s,  2180 MiB,  3404 MiB
      The two agree to 2e-13. `_opt` is faster everywhere and lighter on whole-process memory (plain's extra memory
      is inside Psi4's MO-basis second-derivative ERI transform); plain is lighter only on numpy-held arrays. `_opt`
      still crashes with frozen core.
      2026-12-22 (user): drop the plain Hessian, keep `_opt`; frozen core has no meaning for RHF; analytic routes stay
      in real arithmetic with sign changes for imaginary perturbations (stage H); triangle for x = y, full tensor
      otherwise. Committed: `analytic_hessian.EnergyHessian(parameters).compute_hessian(derivative,
      orbitals)` takes an EnergyDerivative (HESSIAN, LENGTH_GAUGE_APT; any real 'geom'/'F_el' pair, e.g. the
      polarizability); `analytic_apts.py` removed; callers and tests 014/022/023/033 moved; test_034 added. All recorded
      results reproduced (non-canonical to 5e-14), frozen core fixed.
      Canonical orbitals with near-degenerate orbitals: NH3/6-31G* has an occupied pair 1.6e-7 apart, so the
      canonical U_oo reaches 9e5, and the `_opt` form, quadratic in U, lost 2e-4 (APT) and 4e-3 (Hessian). User
      (2026-12-22 14:39): option B, keep both orbital choices everywhere (the code validates new theories) and raise; non-canonical
      is the default. `_solve_cphf` raises when a kept dependent pair is closer than DEGENERACY_THRESHOLD = 1e-5 E_h
      (rounding ~ machine epsilon / gap^2, ~1e-6 there; NH3 1.6e-7 below, H2O2 lone pairs 1.6e-4 above). This also
      reaches the canonical AATs and VG APTs: test_022's canonical NH3 LG and VG tests now check the raise.
- [x] Done (2027-01-01 15:47, branch `feat/convergence`, commit 334ef08; test_038): every solver raises
      `utils.ConvergenceError` at max_iterations when not converged. Was: stop, rather than continue, when a convergence criterion is not met. Today every
      iterative solver runs on after max_iterations: the SCF issues a RuntimeWarning (`hf_wfn.py:151`); CID, CISD and
      CCSD issue warnings (`ci_wfn.py` 138/273/399/557, `cc_wfn.py:203`); the analytic CID and CISD amplitude responses
      only print "Not converged." (`analytic_tensors.py` 380, 474). Each should raise at that point. Noticed while
      reading: the CISD and CCSD failure checks test rms_t2 but not rms_t1 (`ci_wfn.py` 400/558, `cc_wfn.py:204`),
      although their convergence test uses both.
- [x] Done (2027-01-01 15:47, branch `feat/convergence`, commit 334ef08; test_038): `e_convergence_correlated` and
      `t_convergence` (user's name; the norm of the amplitude change between iterations, not the residual), defaulting
      to e_convergence / d_convergence. Was: convergence criteria for the correlated methods (CISD, CCSD; likely CID, MP2 amplitudes
      and Lambda too) separate from the HF ones. Today every solver reuses `e_convergence` and `d_convergence`, which
      were set for the SCF. Needs new parameter keys (names and defaults to be decided with the user) in
      `config.validate_parameters`.
- [x] H. Phase space: momentum Hessian onto the shared solver; analytic phase-space AAT d2E/dP dB (derive in the
      notes first; check against the finite-difference phase-space AAT in test_030).
      2026-12-30 20:04: done, uncommitted. `EnergyHessian` takes every pair: two real or two imaginary perturbations
      share `_second_derivative_element` (only the coupling J differs), a real and an imaginary one return the
      nuclear part. Phase-space AAT matches finite difference to 1.5e-8 (also from a shifted gauge origin); the
      momentum Hessian's electronic part matches a large-step (0.2) finite difference to 2.7e-12 against 1.9e-7, so
      finding (1) below no longer holds. `ps_analytic_hessian.py` removed (user, 2026-12-30); test_030 compares with
      `EnergyHessian`. Zeta-tilde question settled: built without it, agreement with finite difference confirms it.
      2026-12-22 16:05: derivation in red in `~/Documents/Notes/general_hessian/general_hessian_theory.tex`, subsection
      "Generalized RHF Energy Second Derivatives" (restored 2026-12-23 13:41 after a brief removal), awaiting review; 2026-12-23 15:12 rewritten in the Lagrangian style (no second-order response;
      general form also covers non-canonical reference orbitals). No code yet.
      Phase-space notes (`~/Documents/Notes/phase_space_vcd/theory_hf.tex`) cover the momentum Hessian but not the
      phase-space AAT: missing B in the Hamiltonian, the nuclear -m^n.B term (Duston Eq. 49), the -d2E/dPdB sign and
      +M/2 conversion, and the basis-free Gamma definition (section stops mid-sentence ~line 410). Checks in `verify/` there.
      Findings for the code: (1) the momentum Hessian's electronic part is ~1/M^2 (~3e-7), below the finite-difference
      noise, so test it against the old ps_analytic_hessian (new form agrees to 3e-11), not finite difference alone;
      the phase-space AAT (~1/M) is checked by finite difference (1.5e-8). (2) The old routine's Zeta-tilde (Gamma^2)
      term is not in the Hamiltonian (integrals.py says so) and changes nothing measurable here (3e-11). (3) A real
      and an imaginary perturbation give zero electronic second derivative, term by term.
- [ ] TO-DO (2026-12-30): standard GIAOs in `EnergyHessian`. In place: the element formula keeps the overlap and
      two-electron terms in the imaginary form (eq:d2E_imaginary, checked with random GIAO-like arrays in test_034).
      Missing: an integral source (Psi4 has none), the CPHF Im B right-hand side with skeleton terms (notes 1.1.2),
      lifting the `_solve_cphf` raise for imaginary basis-dependent perturbations, the real skeleton second
      derivatives for H,H in `_skeleton_second_derivatives`, and the `magnetic_gauge_origin == 'GIAO'` raise.
- [ ] TO-DO (2026-12-30): H,H; A,A; H,A second derivatives (magnetizability and relatives) need the diamagnetic
      terms in hamiltonian.py first; P,A needs the coupling of Gamma to the vector potential derived.
      `OMITTED_SKELETON_PAIRS` raises until then.
- [ ] TO-DO (2026-12-30): distributed-origin phase-space AAT in `EnergyHessian` (per-atom gauge origin, as the
      finite-difference `distributed_origin=True` does); today only the single gauge origin of
      `compute_magnetic_gauge_origin` is used.
- [x] Done (marked 2027-01-01 18:16; commit 6ba8940, merged in #17): readability pass, code written like the derivation (notes' symbols, one visible
      expression per equation, pseudo-equation comments above it, no references to the user's notes in code). User
      reviews afterwards rather than approving each change. Order: analytic_hessian.py (done, commit 6ba8940; revert
      point a761458) -> CPHF side of analytic_base.py (done 2026-12-31 21:31, commit 6ba8940) -> analytic_tensors.py
      (done 2026-12-31 22:03, commit 6ba8940). Citations of the user's notes/manuscripts: none left in apyib/.
- [x] Done (2027-01-01 15:29, branch `feat/optional-fields`, commit e68d04d): optional fields
      F_el, F_mag, F_mom (`perturbations.get_field`); test_037. Next: convergence (ConvergenceError,
      `e_convergence_correlated`, `t_convergence`, defaults from the SCF values), then the shared ERI transform.
- [ ] Open (2027-01-01): `config.validate_parameters` is called nowhere in the package, so its required keys and
      defaults are not enforced. Wiring it into `energy()` / `Hamiltonian` would fill the defaults in place; ask.
- [x] Done (2027-01-01 18:45, branch `refactor/shared-eri-transform`, commit 5828c94; test_039): names kept, <pq|rs>
      returned, spin rule (p,r),(q,s). Was: TO-DO (2027-01-01, own branch after `analytic-cphf` is merged): one AO-to-MO two-electron transform in
      utils.py. The same four-step transform is written in `AnalyticDerivative._setup_mo_basis` and
      `utils.compute_ERI_MO`, and the (pr|qs) -> <pq|rs> swap is repeated after the call in mp2_wfn.py (spatial and
      SO) and cc_wfn.py. Plan: one utils function taking the orbital coefficients explicitly (all orbitals for the
      analytic derivatives, the active slice `t` for the correlated wavefunctions) and returning <pq|rs>, the ordering
      in its name and docstring; `_setup_mo_basis`, `compute_ERI_MO` and the wavefunction modules call it. Do NOT move
      the whole `_setup_mo_basis` bundle to utils: it is all-electron (core orbitals, all-electron Fock) with Psi4's
      MintsHelper and atom list, while the wavefunction code uses active orbitals and folds the frozen core into h
      (`compute_F_MO`); one shared bundle would let one convention silently stand in for the other. Check against the
      full fast suite, not only the analytic tests (it touches the energy code).
- [ ] TO-DO (2027-01-01): GIAO orbital response. `_fill_orbital_response`, `_fock_derivative` and the CPHF right-hand
      side in `_solve_cphf` raise NotImplementedError for an imaginary basis-dependent response. Derive in
      `~/Documents/Notes/general_hessian/general_hessian_theory.tex` first, with U = i u and S^B = i s (s
      antisymmetric): orthonormality gives u_qp = u_pq - s_pq, so (Claude's quick working, unchecked) the
      occupied-virtual block is u_ia = u_ai - s_ia and the non-canonical blocks are +1/2 s (opposite sign to the
      real -1/2 S); the dependent-pair and dF overlap terms and the right-hand side B are not worked out. Psi4
      also lacks GIAO integrals, so a numerical check needs them from elsewhere.
- [x] Done (2027-01-01 12:00, commit ec3f47e): analytic RHF energy gradients, `analytic_gradient.EnergyGradient`; test_035.
      Then push `analytic-cphf` and open a PR into main (user wants the gradients on this branch first).
- [x] Done (2027-01-01 11:24, committed 6ba8940): test gap in test_033 closed by
      test_h2o2_canonical_matches_finite_difference -- H2O2/STO-3G, canonical, full normalization, CID/CISD, AAT and
      VG APT, against the spatial_LU finite difference at a step of 1e-6 for both perturbations (the CISD paper's
      step; analytic vs FD ~3e-8). The sign flip of the U^F_ac term fails all four; the H2O tests still miss it.
- [ ] Open (not a bug, user chose not to pursue 2027-01-01): at a step of 1e-4 the correlated FD AAT/VG APT error
      is 5e-6 (paper H2O2 geometry) to 2e-4 (moldict H2O2), against 1.6e-7 for RHF. It falls four-fold per halved
      nuclear step, is the same for full and intermediate normalization, and the orbital-energy gaps of the two
      geometries are alike, so why the amplitudes curve more at one geometry is unexplained. After extrapolating
      in the nuclear step, an h_R-independent leftover (~2e-5 AAT, ~2e-6 VG APT, B_y columns, same with the
      distributed origin) remains -- most likely field-step error, unchecked (halve h_F at fixed h_R to settle).
      The analytic tensors reproduce the CID FD AAT paper's H2O2/STO-3G table to every printed digit and the CISD
      paper's H2O2/6-31G table to 1e-7; apyib's FD reproduces the CISD paper's FD column to 1.1e-7 at 1e-6.
- [ ] Open (user decision): the code names CI coefficients t1/t2 (from ci_wfn); the CISD AAT notes use c_i^a, c_ij^ab.
- [ ] TO-DO (user, 2026-12-31): asymmetric (one-response) form of the energy second derivative, so a mixed pair solves
      CPHF for one perturbation only (the APT and phase-space AAT now also solve the 3N nuclear/momentum responses).
      Derive in `~/Documents/Notes/general_hessian/general_hessian_theory.tex` first. Start from Eq. 51
      (eq:d2L_four); differentiate the stationarity condition dL/dC = 0 (solution Eq. 39, origin of Eq. 19
      eq:cphf_general) with respect to beta and contract with dC/d alpha; with the bracket of Eq. 49
      (dC/d alpha . d2L/dC d eps_ji = -d2L/d eps_ji d alpha, since dS/d alpha = 0) the sketch gives
      d2E/d alpha d beta = d2L/d alpha d beta + d2L/dC d alpha . dC/d beta + sum_ij d2L/d eps_ji d alpha . d eps_ji/d beta,
      with d2L/d eps_ji d alpha = -2 S^alpha_ij. Not yet worked in the notes' style or checked numerically. Then
      substitute Eqs. 52 and 54 for the RHF form (parallel to Eq. 63) and its real/imaginary specializations.
      Keep the symmetric form too: it is quadratic rather than linear in CPHF error, exactly symmetric for x = y,
      and gives the transpose check. Related saving: caching U^R across the Hessian, APT and AAT calls in a VCD run.
- [ ] TO-DO (user, 2026-12-31): `_setup_mo_basis` (`analytic_base.py:119`) repeats `utils.compute_ERI_MO` (same four
      contractions, plus the swap to <pq|rs> that callers of the utils version do themselves) and builds the Fock matrix
      that `utils.compute_F_MO` builds. They differ only under frozen core: the utils versions keep the active
      orbitals and fold the core into h (returning E_fc); the analytic code needs every orbital. User's proposal: raise
      on `freeze_core=True` for any RHF method (frozen core has no meaning for RHF), so the matrices are full size there,
      then reuse the utils functions. Points to settle first: (1) the analytic MP2, CID and CISD tensors also call
      `_setup_mo_basis` with frozen core on, and their CPHF still needs all orbitals (frozen core changes which
      dependent pairs are solved, `analytic_base.py:264`), so the utils functions need a full-orbital option or the
      base keeps its own transform for that case; (2) RHF tests that run frozen core on and expect no change (test_034
      frozen-core tests, test_032 frozen core on/off, the RHF cases of test_011/012/033) become raise tests.
- [x] Fixed (2027-01-01 15:14, branch `fix/small-bugs`, commit 65b0f1a; test_031): `hf_wfn.py:88` tested `parameters.get('P_nuc') != None`, which raises for a numpy
      array; a list works.
- [ ] Later (needs GIAO integrals): derive the extra tensor terms for field-dependent orbitals. The CPHF side is already
      in the notes (skeleton terms kept in eq:cphf_general); the tensor side is not.

## 2026-12-18 14:30 -- Phase space as a nuclear-momentum perturbation (branch `consolidate-fd-tensors`)

Committed b449d82 (general driver), 6a9dbca (energy derivatives as data), d7453e0 (`P_nuc` as a Hamiltonian
perturbation), 88d84e3 (Gamma sign). Branch not pushed.

### TO-DO

- [x] 2026-12-21: user's script `~/Documents/Projects/phase_space_VCD/initial_hf_testing/apyib_input.py` converted
      with +M/2 in both gauges and `M_PS = I_PS + J` (lines 198, 206-207, 291; at the user's request). Derivation:
      Duston 2024 Eq. 90 with Stephens 1987 Eqs. 8-9; the nuclear moment (Stephens 1985 Eq. 17) converts with the same
      +M/2.
- [ ] Titouan's rotational strengths are opposite to Gaussian and apyib on nearly every mode, with matching sizes:
      a global sign on his side (e.g. <0|mu_mag|1> in place of <1|mu_mag|0> in Stephens 1985 Eq. 43). Not checked.
- [ ] Theta uses one sigma for all atoms; Tao et al. 2024 (JCP 161, 204107) use per-atom sigma_A (1/sigma^2 = 3.79 H,
      3.27 C, 2.42 O) with mass prefactors, and Tao et al. 2025 use beta = 2 sqrt(2) sigma. A per-atom sigma would be
      the general form.
- [ ] The `ps_bf_` prefix on the Gamma parameter names is now redundant (one formulation); renaming breaks scripts.
- [ ] Other user scripts outside the repo may still use removed methods (`compute_Hessian`, `compute_APT`,
      `compute_ps_AAT`, `compute_ps_DO_AAT`, gradients) and removed keys (`hamiltonian`, `ps_formulation`, now
      ignored; an `'atomic-orbital'` script silently gets the basis-free Gamma). 2026-12-21: `apyib_input.py` in
      `~/Documents/Projects/phase_space_VCD/initial_hf_testing/` updated to `compute_energy_derivative` (lines
      190-195, 201, 212-213); not yet run.
- [x] Stage two (analytic consolidation, general CPHF). (Marked 2027-01-01 18:16: done, merged in #17.)
- [x] 2026-12-21: `compute_displaced_states` energies take the energies' own type: float64 for a real calculation,
      complex128 (imaginary part kept) in a magnetic field or with nuclear momentum. Never forced either way, so a real
      calculation does no complex arithmetic. Whether to raise on a large Im E for RHF/MP2/CI (a sign of a bra-ket
      conjugation error) but not for CCSD (non-Hermitian, Im E can be genuine) is deferred to the CC FD AAT work.
- [x] 2026-12-18: Gamma sign settled. The Theta p / Theta L transposes ("to match Titouan") were removed; Gamma now
      follows Tao et al. 2025 Eq. 33 (Titouan's get_ETF/get_Jmat use the same sign) and satisfies the translation
      (Eq. 30) and rotation sum rules. With +M/2, paper-sign Gamma matches the analytic AAT in sign 10/10 in both
      gauges. The transposes had been compensating the -M/2 in the user's script.
- [x] 2026-12-18: phase-space Hamiltonian as an ordinary perturbation (`P_nuc` alone, both switches removed).
- [x] 2026-12-18: distributed origin without `magnetic_gauge_origin == 'distributed-origin'` now raises.

## 2026-12-17 -- Spatial LU AATs added (branch `lu`, committed 70477da)

`aats.py` gains `compute_spatial_aats_LU`, `convert_spatial_coefficients`,
`compute_spatial_normalization`, and `contract_spatial_doubles`, mirroring the SO
LU pair. The update transcribes the red spatial lines of §1.3.4 of the notes
(`T1 = d~_i^a`, `T2 = 4 d~_ij^ab`). Checked elementwise against
`convert_SO_coefficients` on random complex closed-shell coefficients (to 4e-15,
frozen core 0/1/2), and seven deliberate mistakes were all caught. On H2O/STO-3G,
same inputs, intermediate normalization, it matches the spatial determinant route
to ~2e-15 for CISD, and for MP2/CID once the cross terms below are included.

### TO-DO

- [x] 2026-12-17: reference-doubles cross terms (`I_0D`, `I_D0`) moved out of the
      `method == 'CISD'` branches of `compute_spatial_aats`, so MP2 and CID include
      them. Intermediate normalization now matches spatial LU to <= 5e-15 for MP2,
      CID, CISD, frozen core on and off.
- [x] 2026-12-17: `compute_spatial_aats` normalization rewritten to the SO/LU form
      (raw amplitudes, one N per side of each overlap). Chosen for clarity: the old
      placement converged to the analytic AATs equally well (H2O and H2O2/STO-3G,
      error/h^2 within 1%). Spatial LU and spatial determinant now agree to <= 3e-15
      with full and intermediate normalization, MP2/CID/CISD, frozen core on and off.
- [x] 2026-12-17: single-wavefunction check (one spatial solve, amplitudes and
      overlaps converted exactly to spin orbitals): spatial det, spatial LU, SO LU
      agree to <= 3e-15 on H2O/STO-3G, MP2/CID/CISD, frozen core on/off, both
      normalizations; adding the SO determinant route on (H2)2/STO-3G (4 elements per
      method, no core) agrees to <= 9e-14. Separate `X` and `X_SO` solves agree only to
      convergence. Script: job tmp `single_wavefunction.py` (not kept in the repo).
- [x] (Marked 2027-01-01 18:16: fixed; `FiniteDifferenceTensor` builds the overlaps for RHF too, for the LU routes.) Was: neither LU caller supports RHF: `AAT.__init__` builds the `up/un/pu/nu`
      overlaps only for non-RHF methods.
- [x] 2026-12-17: analytic CID/CISD AATs and CID/CISD VG APTs now honor
      `normalization='intermediate'`. The density normalization is `N_density`, so it
      no longer overwrites the requested `N` (`analytic_aats.py` CISD and CID,
      `analytic_apts.py` CID); `compute_CISD_APTs_VG` had no intermediate branch at all
      and now has one. Covered by 8 new tests (H2O/STO-3G, frozen core on/off) in
      `test_020`, `021`, `025`, `026` against finite difference; all 8 fail on the old
      code. `'full'` unchanged (existing 48 analytic tests pass).
- [x] 2026-12-17: `vg_apts_fd.py:compute_spatial_vg_apts` given the same two changes
      as `compute_spatial_aats` (cross terms out of the CISD branch; raw amplitudes with
      one N per side of each overlap). Agrees with analytic VG APTs to ~3e-7 for
      MP2/CID/CISD, frozen core on/off, both normalizations; `test_012`, `test_014`
      pass. The 4 intermediate VG APT references in `test_025`/`026` were regenerated
      from the fixed route (CID moved by 2e-8).
- [x] 2026-12-17: LU AAT tests added to `test_011_AAT.py` (committed af5ef79):
      identity overlap leaves coefficients unchanged; conversion equals the brute-force
      determinant-pair overlap (random complex, 5 sizes incl. frozen core) and spatial
      rebuilds SO elementwise; H2O/STO-3G spatial LU and SO LU equal the spatial
      determinant route to 1e-12 (MP2/CID/CISD x frozen core x both normalizations);
      SO LU equals the SO determinant route on (H2)2, 4 largest elements (`slow`,
      ~150 s per method). 12 of 12 mutations caught. Committed 2026-12-17.
- [x] 2026-12-17: RHF on both LU routes. `__init__` builds `overlap_uu/up/un/pu/nu` for
      every method; both conversions fill empty doubles with zeros; new
      `AAT.spin_orbital_overlap` writes RHF's spatial overlaps in spin orbitals for the SO
      LU caller and raises for a correlated spatial method. Tests: RHF conversion gives
      the occupied-block determinant, `spin_orbital_overlap` by hand, H2O RHF LU routes
      vs both determinant routes. 4 of 4 mutations caught.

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

## 2026-12-17 -- AAT / VG APT consolidation, finite-difference stage done (branch `consolidate-fd-tensors`)

- New `perturbations.py` (`FieldPerturbation`, `MAGNETIC_FIELD`, `VECTOR_POTENTIAL`, the two
  nuclear-term functions), `fin_diff_tensors.py` (`FiniteDifferenceTensor`),
  `fin_diff.DisplacedWavefunctions` / `compute_displaced_wavefunctions`,
  `parallel.compute_parallel_tensor`. `aats.py` and `vg_apts_fd.py` removed.
- Oracle (saved old modules, H2O/STO-3G, every element, both normalizations): AAT
  identical (0.0) on every route; VG APT within 2e-13 (same arithmetic reordered,
  amplified by 1/(2 h h) = 5e7). Spin-orbital routes on (H2)2: AAT 0.0, VG APT <= 1e-14.
- VG APT LU test bound is 1e-11, set from that measured rounding level (LU vs determinant
  up to 1e-12 for CISD), not 1e-12 as for the AAT.
- 9 of 9 mutations of the new layers caught.
- [x] (Marked 2027-01-01 18:16: done, merged in #17; duplicate of the stage-two entry above.) Stage two (analytic): one routine per method taking the perturbation; fully
      general CPHF (real/imaginary and basis-moving become perturbation properties);
      analytic routines return electronic and nuclear parts separately (the analytic VG
      APTs and LG APTs still add the nuclear term internally, `analytic_apts.py` ~97-105,
      ~198-206); `vcd.py` inputs to follow.

### Decisions for the consolidation

- Finite difference first, analytic second. Rename everywhere (no wrapper names kept).
- A perturbation description carries: parameter key (`F_mag`/`F_mom`), AO operator
  (-1/2 angular momentum / -nabla), the tensor constant (1 for AAT, 2 for VG APT, from
  the definitions in `lgoi_hf_vcd/theory.tex` lines 51 and 117; the step factor
  1/(4 h_R h_field) is shared), and the nuclear term.
- Nuclear term: one routine computes both parts and returns electronic and nuclear
  separately (user's choice, 2026-12-17); `vcd.py` and `analytic_apts.py` stop adding
  them in their own places.
- CPHF: fully general -- real/imaginary character and whether the perturbation moves the
  basis functions become properties of the perturbation, not signs passed at each call.
- [x] Done (2027-01-01 18:45, same branch): the unused imports of `compute_F_SO` and `compute_ERI_SO` in freq.py and
      vcd.py removed.
