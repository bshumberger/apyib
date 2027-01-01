# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `e_convergence_correlated` and `t_convergence`: convergence thresholds for the CI and CC amplitudes and the
  analytic amplitude responses, separate from the SCF's; left out, they take `e_convergence` and `d_convergence`.
- `utils.ConvergenceError`, raised when a solver reaches `max_iterations` without converging.
- The fields `F_el`, `F_mag` and `F_mom` are optional, like `P_nuc`: a field left out of the parameters, or
  set to None, is no field. `perturbations.get_field` reads one as a vector.
- `analytic_gradient.EnergyGradient(parameters).compute_gradient(derivative)`: analytic RHF energy first derivatives,
  the nuclear gradient (`NUCLEAR_GRADIENT`) and the dipole moment (new `DIPOLE_MOMENT`), nuclear parts included;
  imaginary perturbations return their nuclear part, zero at zero field and momentum.
- test_033 compares the canonical CID and CISD AAT and VG APT on H2O2, which has no symmetry, against the LU
  finite difference at a step of 1e-6.

- `EnergyHessian.compute_hessian` takes imaginary perturbations: the momentum Hessian (`MOMENTUM_HESSIAN`) and the
  phase-space AAT (`PHASE_SPACE_AAT`), nuclear parts included; a real and an imaginary perturbation return the
  nuclear part, the electronic part vanishing. GIAOs and pairs needing the diamagnetic terms raise.

- `analytic_hessian.EnergyHessian(parameters).compute_hessian(derivative, orbitals)`: analytic RHF second
  derivatives for any real pair of nuclear displacements and electric fields, taking the same
  `EnergyDerivative` as `fin_diff.compute_energy_derivative` (`HESSIAN`, `LENGTH_GAUGE_APT`, or e.g.
  the polarizability). Covered by `test_034_energy_hessian.py`.
- The CPHF solver raises when a dependent pair it solves (every occupied-occupied and
  virtual-virtual pair for canonical orbitals) is closer in energy than 1e-5 E_h, where the
  canonical response is undefined or too large for the second derivatives to stay accurate.
- `analytic_tensors.AnalyticTensor(parameters, perturbation).compute_tensor(normalization, orbitals, gauge)`:
  analytic RHF, MP2, CID, and CISD AAT (common or distributed origin) and VG APT, returning
  electronic and nuclear parts, like `FiniteDifferenceTensor`. Covered by
  `test_033_analytic_tensors.py`.
- `vcd.compute_distributed_origin_term(geom, APT)`: (1/4) eps Y P, referring a
  distributed-origin AAT to the coordinate origin (Stephens 1987, Eq. 26).
- `perturbations.ORBITAL_RESPONSE`: how each perturbed parameter enters the CPHF
  equations (`OrbitalResponse`: `imaginary`, `basis_dependent`). Covered by
  `test_032_cphf.py`.
- Spin-orbital CCSD (`cc_wfn.py`, method `CCSD_SO`), giving energies and t
  amplitudes. Validated against Psi4 to ~1e-13 for H2O2/STO-3G and H2O/6-31G*
  with and without frozen core, and against CFOUR through the phase-invariant
  amplitude norms.
- CCSD Lambda amplitudes, requested with `parameters['solve_lambda']`.
  `solve_CCSD_SO` returns a fixed 5-tuple `(E, t1, t2, l1, l2)` and `energy()`
  exposes the Lambda amplitudes as `T_list[3]` and `T_list[4]`, so a displaced
  geometry or field can collect everything a finite-difference CCSD AAT needs
  from one call. Validated against CFOUR: `||L1_AA||` and `||L2_AB||` agree to
  6e-10 and 1e-10 for H2O2/STO-3G.
- The CCSD T residuals are factored into the one-particle intermediates `F_ae`,
  `F_mi`, `F_me` and the two-particle `W_mnij`, `W_abef`, `W_mbej`, each built by
  its own method. The doubles residual folds onto representatives carrying the
  permutation operators `P(i,j)` and `P(a,b)`.
- Test coverage: `test_027_CCSD_SO.py` (6 tests) and
  `test_028_CCSD_Lambda_SO.py` (7 tests), including complex-arithmetic checks
  that catch bra-ket index inversions invisible to real arithmetic.
- Velocity-gauge (VG) atomic polar tensors for MP2, CID, and CISD, extending the
  existing HF-level implementation to correlated wavefunctions and enabling VCD
  spectra at correlated levels in the velocity gauge. Implemented via two
  independent routes and cross-validated against each other: analytic
  (`analytic_apts.compute_{MP2,CID,CISD}_APTs_VG`) and finite difference
  (`vg_apts_fd.VG_APT`, driven by `fin_diff.compute_VG_APT`). The two agree to
  ~3e-7 on H2O/STO-3G at step 1e-4, the finite-difference truncation limit.
- `vg_apts_fd.py`: new `VG_APT` class, mirroring `aats.py:AAT` including the MO
  phase-alignment machinery for displaced geometries.
- `F_mom` momentum (nabla) perturbation, applied in `hamiltonian.py` via
  `mints.ao_nabla()` and given an optional default in `config.py`.
- `parallel.compute_parallel_vg_apt` for parallel finite-difference VG APTs,
  following the AAT pattern (serial SCF, parallel tensor contractions).
- Test coverage: `test_012_VG_APT_FD.py` (finite difference),
  `test_014_VG_APT_parallel.py` (parallel driver), and
  `test_024/025/026_{MP2,CID,CISD}_VG_APT.py` (analytic, 8 cases each covering
  H2O2/STO-3G and H2O/6-31G* with canonical/non-canonical orbitals and frozen
  core on/off).

### Changed
- `utils.compute_ERI_MO(ERI_AO, C)` is the one AO-to-MO two-electron transform, used by the wavefunctions and the
  analytic derivatives, and returns `<pq|rs>` in place of `(pr|qs)`; `compute_ERI_SO(ERI_MO)` takes and
  returns `<pq|rs>`, and `compute_ERI_SO` / `compute_F_SO` no longer take `wfn`. Scripts calling the old forms
  must be updated.
- Every iterative solver raises `ConvergenceError` when it does not converge, in place of a warning (SCF, CI, CC)
  or a printed message (the analytic CID and CISD amplitude responses). The amplitude change is measured as a
  true norm, sqrt(sum |t_old - t|^2), so complex amplitudes (in a magnetic field) are tested correctly.
- `Hamiltonian.E_nuc` includes the nuclear magnetic moment in the magnetic field,
  -m^n . B with m^n = sum_A Z_A/(2 M_A) (R_A - R_O) x P_A (Duston et al. 2024,
  Eq. 49), when both `P_nuc` and `F_mag` are set. The finite-difference
  phase-space AAT therefore includes its nuclear part Z/(2M) eps R (Eq. 58).
- `vcd.compute_vcd_from_input(Hessian, APT, AAT_electronic, AAT_nuclear, gauge)`
  and `compute_LGOI_vcd_from_input(Hessian, APT_LG, APT_VG, AAT_electronic,
  AAT_nuclear)` take the nuclear AAT instead of building the common-origin one
  themselves; `gauge='distributed-origin'` refers the AAT to the coordinate origin.
- Analytic routines build their perturbation derivatives from three shared
  builders in `analytic_base.py`: `_skeleton_derivatives` (dH/d alpha for nuclear
  position, electric and magnetic fields, vector potential, nuclear momentum),
  `_fock_derivative` and `_eri_derivative`. Every F^alpha is now the physical
  dH/d alpha, so the compensating signs in the LG and VG APT contractions are
  gone. Nuclear responses in the AATs and VG APTs are solved one atom at a time.
  Results unchanged (140 tensors).
- Every analytic CPHF solve (RHF/MP2/CID/CISD AATs and VG APTs, the RHF DO AAT,
  the LG APT, both Hessians) goes through one solver,
  `AnalyticDerivative._solve_cphf(m, kernel, F_alpha_all, S_alpha_all, orbitals)`,
  which takes its real or imaginary form from the perturbation instead of
  `sign` / `ov_sign` / `dep_sign` arguments. `_build_cphf_A` became
  `_build_cphf_kernel(m, response)`. The CID and RHF DO AAT inline solves are
  gone. Results unchanged (140 tensors to 2e-13; the canonical optimized
  Hessian on H2O2 to 6e-11, rounding magnified by an 8e-4 orbital gap).
- Restored `@pytest.mark.skip` markers on the slow spin-orbital AAT cases in
  `test_013_AAT_parallel.py`.
- Finite-difference AATs and VG APTs now come from one class,
  `fin_diff_tensors.FiniteDifferenceTensor`, which takes the field paired with
  the nuclear displacements (`perturbations.MAGNETIC_FIELD` or
  `perturbations.VECTOR_POTENTIAL`). `fin_diff.compute_displaced_wavefunctions`
  and `parallel.compute_parallel_tensor` replace the separate AAT and VG APT
  drivers. Element routines return the electronic part; `compute_tensor` and
  `compute_parallel_tensor` return the electronic and nuclear parts separately.
  The biorthonormal (LU) routes now serve VG APTs as well.
- `vcd.py` takes the AAT nuclear term from `perturbations.compute_AAT_nuclear_term`.
- The phase-space Hamiltonian is now a nuclear-momentum perturbation: a nonzero
  `P_nuc` adds `-i P.Gamma/M` to the Hamiltonian, with no switch. The basis-free
  Gamma moved to `integrals.compute_phase_space_coupling`, returning a
  `PhaseSpaceCoupling`; `ps_analytic_hessian` builds it directly. Results are
  unchanged to within SCF convergence (exact at nonzero P).
- One finite-difference driver, `fin_diff.compute_energy_derivative`, now computes
  every first and second energy derivative (Hessian, APT, nuclear and magnetic
  field gradients, momentum Hessian, phase-space AATs), serially or with a
  process pool. `fin_diff.displace` applies steps to a copy of the parameters,
  so finite-difference runs no longer modify the caller's parameters. Results
  are bit-for-bit unchanged.
- Energy derivatives are now described as data: `perturbations.EnergyDerivative`
  (stepped parameters and sign) with `NUCLEAR_GRADIENT`, `MAGNETIC_FIELD_GRADIENT`,
  `HESSIAN`, `LENGTH_GAUGE_APT`, `MOMENTUM_HESSIAN`, `PHASE_SPACE_AAT`, all
  computed by `compute_energy_derivative(parameters, derivative, steps, ...)`,
  serial or parallel. The distributed-origin gauge is the option
  `distributed_origin=True` and raises unless
  `parameters['magnetic_gauge_origin'] == 'distributed-origin'` (it used to
  return the common-origin result silently). The `finite_difference` class only
  collects displaced wavefunctions. Results are bit-for-bit unchanged.

### Removed
- `ps_analytic_hessian.py`; the momentum Hessian is `EnergyHessian(parameters).compute_hessian(MOMENTUM_HESSIAN)`.
- `analytic_hessian.analytic_derivative.compute_RHF_Hessian`, `compute_RHF_Hessian_opt`, and the
  `analytic_apts` module (`compute_RHF_APTs_LG`), replaced by `EnergyHessian`, which uses the faster
  of the two Hessian formulas (about 25% faster, less memory) for every pair.
- `analytic_aats.compute_RHF_AATs`, `compute_RHF_DO_AATs`, and
  `analytic_apts.compute_RHF_APTs_VG`, replaced by `AnalyticTensor`.
- `analytic_aats.compute_MP2_AATs`, `compute_CID_AATs`, `compute_CISD_AATs`, and
  `analytic_apts.compute_MP2_APTs_VG`, `compute_CID_APTs_VG`,
  `compute_CISD_APTs_VG`, replaced by `AnalyticTensor`, which also gives the
  correlated AATs in the distributed origin. The emptied `analytic_aats` module
  is removed.
- `parallel._hessian_worker` and `parallel._apt_worker` (replaced by the general driver).
- `parameters['hamiltonian']` and `parameters['ps_formulation']`, and the atomic-orbital phase-space formulation (`ps_ao_locality_factor(w)`),
  archived in `attic/phase_space_atomic_orbital.py`.
- `finite_difference.compute_Hessian`, `compute_APT`, `compute_Nuclear_Gradient`,
  `compute_Magnetic_Field_Gradient`, `compute_momentum_Hessian`, `compute_ps_AAT`,
  `compute_ps_DO_AAT`, and `parallel.compute_parallel_hessian` /
  `compute_parallel_apt`: use `compute_energy_derivative` with the matching
  `EnergyDerivative` (wavefunctions: `compute_displaced_states`).
- `aats.py` (`AAT`) and `vg_apts_fd.py` (`VG_APT`), and `fin_diff.compute_AAT`,
  `fin_diff.compute_VG_APT`, `parallel.compute_parallel_aats`,
  `parallel.compute_parallel_vg_apt`, superseded by the consolidated code above.
- `attic/aats.py`, `attic/rotational_strength.py`, and `attic/finite_difference.py`,
  the 2024 Hartree-Fock finite-difference AAT code, superseded by `fin_diff.py` and
  `fin_diff_tensors.py` (`attic/finite_difference.py` no longer imported).
- Python 3.10 support. Python 3.10 reached end of life in October 2026, and
  conda-forge no longer builds Psi4 for it. The last Psi4 3.10 build accepts
  `einsums` 1.1.6, which it was not built against, so `import psi4` fails.
  The minimum is now Python 3.11; CI tests 3.11 and 3.12.

### Fixed
- Tests could fail with Psi4's PSIO_ERROR 18 when an earlier test in the same worker left Psi4 scratch files;
  every test now starts from clean scratch files (apyib/tests/conftest.py).
- `frequency.compute_freq_from_input` without a momentum Hessian raised NameError.
- A numpy array for `P_nuc` raised in the SCF's check for whether it is given.
- A `gauge_origin` given without `magnetic_gauge_origin='distributed-origin'` was silently ignored; it now
  raises ValueError.
- The optimized RHF Hessian crashed with frozen core: it took the frozen-core two-electron
  integrals. Frozen core has no meaning for RHF, and the result no longer depends on it.
- `FiniteDifferenceTensor.compute_nuclear_term` measured nuclear positions from
  the coordinate origin even when `gauge_origin` moved the magnetic origin, so the
  electronic and nuclear parts referred to different origins. Both now use
  `perturbations.compute_magnetic_gauge_origin`.
- `finite_difference.compute_displaced_states` stored the total energies in a
  real array, dropping the imaginary part of a complex energy (magnetic field,
  nuclear momentum) with a ComplexWarning. The array now takes the energies'
  own type: real for a real calculation, complex otherwise.
- The basis-free phase-space coupling Gamma had the opposite sign to Tao et al.,
  JCP 162, 144111 (2025), Eq. 33: the Theta p and Theta L integrals were
  transposed before antisymmetrizing. Gamma now satisfies the translation and
  rotation sum rules, and the phase-space AATs change sign. Converting them to
  Stephens's AAT takes +M/2.
- `compute_ps_AAT` and `compute_ps_DO_AAT` passed `print_level` as `energy`'s
  `return_H` argument, so any `print_level > 0` crashed.

## [1.0.0] - 2026-06-19

First stable release, following a staged modernization of the package.

### Added
- NumPy-style docstrings across the public API, and inline reference-style
  comments throughout the analytic-derivative core (CPHF machinery, Hessian,
  APT, and AAT contractions).
- `AnalyticDerivative` base class (`analytic_base.py`) providing a single shared
  RHF SCF, MO-basis setup, and a vectorized CPHF solver (`_solve_cphf`) shared
  by the analytic Hessian, APT, and AAT modules.
- Parameter validation and defaults layer (`config.py`).
- Parallel finite-difference driver (`parallel.py`): `compute_parallel_hessian`,
  `compute_parallel_apt`, and `compute_parallel_aats`.
- `utils.total_energy` helper.
- `docs/developer_notes.md` with diagnostic and verification snippets.
- Opt-in slow-test CI job and `pytest-xdist` support for parallel test runs.

### Changed
- CI runs on Ubuntu and macOS across Python 3.10–3.12, using the conda
  environment file; slow tests are excluded from the default run.
- Method dispatch in `energy.py` and `parallel.py` now raises clear errors on
  unknown methods instead of failing silently.
- CPHF solves are vectorized across all perturbation directions at once.
- Diagnostic prints in the analytic AAT and CI modules are gated behind
  `print_level`.

### Removed
- Legacy `analytic.py` (archived to `attic/`).
- Dead code: unused `solve_DIIS`, commented-out method drafts and debug blocks.

### Fixed
- CI environment activation (previously ran system Python without numpy).
