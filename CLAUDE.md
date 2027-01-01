# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

`apyib` is a Python library for quantum chemical calculations, focused on computing Vibrational Circular Dichroism (VCD) spectra. It implements RHF, MP2, CID, and CISD methods with both finite-difference and analytic derivative approaches for molecular properties (Hessian, APTs, AATs), plus a spin-orbital CCSD energy solver (`cc_wfn.py`) that is being built out toward CCSD-level AATs.

**Core dependency:** [Psi4](https://psicode.org/) provides AO integrals, basis set handling, and geometry management. All calculations require a working Psi4 installation. Other key dependencies: `numpy`, `opt_einsum`, `scipy`.

## Commands

```bash
# Development install (the test extra pulls in pytest-xdist, required by -n auto below)
pip install -e ".[test]"

# Run fast tests (excludes slow-marked VCD/analytic-Hessian tests)
pytest apyib/tests/ -m "not slow"

# Run fast tests in parallel (recommended; set OMP_NUM_THREADS=1 to avoid BLAS contention).
# -n auto needs pytest-xdist; if it errors with "unrecognized arguments: -n auto",
# the env predates the test extra -- reinstall with pip install -e ".[test]", or drop -n auto.
OMP_NUM_THREADS=1 pytest apyib/tests/ -m "not slow" -n auto

# Run slow tests explicitly (H2O2/aug-cc-pVDZ analytic suite; ~25 min)
pytest apyib/tests/ -m slow

# Run a single test file
pytest apyib/tests/test_002_RHF.py

# Run a specific test function
pytest apyib/tests/test_002_RHF.py::test_rhf_h2o_sto_3g -v
```

## Architecture

All calculations are driven by a `parameters` dictionary:

```python
parameters = {
    'geom': '<psi4-format geometry string>',
    'basis': 'STO-3G',
    'method': 'RHF',        # RHF, MP2, CID, CISD, MP2_SO, CID_SO, CISD_SO, CCSD_SO
    'e_convergence': 1e-12,
    'd_convergence': 1e-12,
    'DIIS': True,
    'freeze_core': False,
    'max_iterations': 120,       # Every solver raises utils.ConvergenceError if it reaches this unconverged
    # Optional:
    'e_convergence_correlated': 1e-12,  # CI/CC energy change; left out: e_convergence
    't_convergence': 1e-12,             # norm of the amplitude change between iterations; left out: d_convergence
    'F_el': [0.0, 0.0, 0.0],   # Electric field; left out or None is no field (perturbations.get_field)
    'F_mag': [0.0, 0.0, 0.0],  # Magnetic field; likewise
    'F_mom': [0.0, 0.0, 0.0],  # Vector potential (nabla), for finite-difference VG APTs; likewise
    'isotopes': {atom_idx: mass},  # Isotopic substitutions
    'P_nuc': ...,                  # Nuclear momentum, natom x 3; nonzero switches on the phase-space coupling
                                   # (also needs 'spherical_grid_points', 'radial_grid_points', 'grid_pruning_scheme')
}
```

### Module Responsibilities

| Module | Class/Function | Purpose |
|---|---|---|
| `config.py` | `validate_parameters()` | Validates the `parameters` dict: checks required keys, rejects unknown methods, fills optional keys with defaults |
| `hamiltonian.py` | `Hamiltonian` | Builds AO integrals (T, V, S, ERI) via Psi4 MintsHelper; handles the field perturbations (`F_el`, `F_mag`, `F_mom`) and the nuclear momentum `P_nuc`, which adds `-i P.Gamma/M` to `V` and sets `T_nuc = P^2/2M`. `E_nuc` is the nuclear potential energy: repulsion, `-mu^n.F` (Psi4), and with both `P_nuc` and `F_mag` set, `-m^n.B`, m^n = sum Z/(2M) (R - R_O) x P (Duston 2024, Eq. 49) |
| `hf_wfn.py` | `hf_wfn` | RHF SCF with DIIS; stores `C` (MO coefficients) and `eps` (orbital energies) |
| `mp2_wfn.py` | `mp2_wfn` | MP2 energy and amplitudes (spatial and spin-orbital bases) |
| `ci_wfn.py` | `ci_wfn` | CID and CISD iterative solvers with DIIS |
| `cc_wfn.py` | `cc_wfn` | Coupled cluster wavefunction object. `solve_CCSD_SO()` is a spin-orbital CCSD solver with DIIS, optionally solving the Lambda amplitudes; both the T and Lambda residuals are factored into intermediates (see CCSD notes below) |
| `energy.py` | `energy()` | Unified entry point: builds `Hamiltonian`, runs SCF, dispatches to post-HF; returns `(E_list, T_list, C, basis)` where `T_list = [t0, t1, t2, l1, l2]` |
| `perturbations.py` | `PERTURBED_PARAMETERS`, `ORBITAL_RESPONSE`, `EnergyDerivative`, `FieldPerturbation` | What a finite difference can step (`geom`, `F_el`, `F_mag`, `F_mom`, `P_nuc`); how each enters the CPHF equations (`OrbitalResponse`: `imaginary`, `basis_dependent`); the energy derivatives as data (stepped parameters and sign): `NUCLEAR_GRADIENT`, `DIPOLE_MOMENT`, `MAGNETIC_FIELD_GRADIENT`, `HESSIAN`, `LENGTH_GAUGE_APT`, `MOMENTUM_HESSIAN`, `PHASE_SPACE_AAT`; and the fields paired with nuclear displacements in overlap tensors, `MAGNETIC_FIELD`, `VECTOR_POTENTIAL` (overlap prefactor, nuclear term) |
| `fin_diff.py` | `compute_energy_derivative()`, `displace()`, `finite_difference`, `DisplacedWavefunctions` | `compute_energy_derivative(parameters, derivative, steps, components=None, distributed_origin=False, num_processes=1)` computes every first and second energy derivative by central differences, serially or with a spawned pool; `displace(parameters, steps)` is the single place a step is applied and returns a copy. The `finite_difference` class only collects phase-aligned displaced wavefunctions: `compute_displaced_states(key, h)` and `compute_displaced_wavefunctions(perturbation, h_R, h_F)` for AATs and VG APTs |
| `fin_diff_tensors.py` | `FiniteDifferenceTensor` | Finite-difference AATs and VG APTs (RHF, MP2, CID, CISD, and the `_SO` methods) from one class taking a `FieldPerturbation`; determinant and biorthonormal (LU) routes in spatial and spin orbitals; `compute_tensor(route, normalization)` returns the electronic and nuclear parts separately |
| `parallel.py` | `compute_parallel_tensor()` | `compute_parallel_tensor(parameters, perturbation, ...)` runs the displaced SCFs and then the element contractions of an AAT or VG APT in spawned pools, returning electronic and nuclear parts. Energy derivatives run in parallel through `compute_energy_derivative(..., num_processes=n)` |
| `analytic_base.py` | `AnalyticDerivative` | Base class for all analytic derivative objects: runs one RHF SCF on construction, provides `_setup_mo_basis()`, `_build_orbital_hessian(mo_basis_bundle, response)` (orbital Hessian A'_pqrs or A''_pqrs in the notes' index order, and the inverse of G_abij = (eps_b - eps_j) delta delta + A_abij; shared by kind), `_solve_cphf(mo_basis_bundle, orbital_hessian, F_alpha_all, S_alpha_all, orbitals)`, the one CPHF solver every analytic routine uses (its fill, `_fill_orbital_response`, branches on the `OrbitalResponse` and, like `_fock_derivative`, raises for an imaginary basis-dependent response, GIAOs; it raises when a dependent pair it keeps is closer in energy than `DEGENERACY_THRESHOLD` = 1e-5 E_h, e.g. canonical orbitals of NH3; every routine keeps both orbital choices, non-canonical by default), the checks shared by the energy derivatives (`_check_zero_field_and_momentum`, `_check_no_giao`), `_skeleton_energy_derivative`, the skeleton part 2 h_ii + (2<ij|ij> - <ij|ji>) - 2 eps_i S_ii of the first and second energy derivatives alike, and the response builders around it: `_skeleton_derivatives(m, key, atom, origin)` (dH/d alpha for `geom`, `F_el`, `F_mag`, `F_mom`, `P_nuc`, with physical signs), `_fock_derivative` and `_eri_derivative` |
| `analytic_gradient.py` | `EnergyGradient(AnalyticDerivative)` | Analytic first derivatives of the RHF energy: `EnergyGradient(parameters).compute_gradient(derivative)` takes a one-parameter `EnergyDerivative` and returns sign * dE of the total energy, nuclear part included: `NUCLEAR_GRADIENT`, `DIPOLE_MOMENT`. No orbital response is solved (the SCF energy is stationary); an imaginary perturbation returns only the nuclear part, zero at zero field and momentum (general_hessian_theory.tex eq:dE_general, eq:dE_imaginary). Raises for a nonzero field or nuclear momentum and for GIAOs |
| `analytic_hessian.py` | `EnergyHessian(AnalyticDerivative)` | Analytic counterpart of `compute_energy_derivative`: `EnergyHessian(parameters).compute_hessian(derivative, orbitals)` takes an `EnergyDerivative` and returns sign * d2E of the total energy, nuclear part included: `HESSIAN`, `LENGTH_GAUGE_APT`, the polarizability, `MOMENTUM_HESSIAN` (P^2/2M included) and `PHASE_SPACE_AAT` (-m^n.B included, from the gauge origin of `compute_magnetic_gauge_origin`). Two real or two imaginary perturbations share one element formula (`_second_derivative_element`, general_hessian_theory.tex eq:d2E_real / eq:d2E_imaginary), in real arithmetic with imaginary parts for an imaginary pair; only the orbital Hessian coupling the two responses differs (A' or A'', the CPHF orbital Hessians with the virtual pair extended to all orbitals, written in their unsimplified form). The formula keeps the overlap and two-electron terms, so it is already the basis-dependent (GIAO) form; GIAOs (`magnetic_gauge_origin='GIAO'`) raise, Psi4 having no GIAO integrals. A real and an imaginary perturbation return only the nuclear part (zero at zero field and momentum; eq:d2E_real_imaginary). Raises for pairs whose skeleton second derivative hamiltonian.py leaves out (`OMITTED_SKELETON_PAIRS`: H,H; A,A; H,A diamagnetic; P,A). Upper triangle only when both perturbations are the same. Independent of frozen core; raises for a nonzero field or nuclear momentum |
| `analytic_tensors.py` | `AnalyticTensor(AnalyticDerivative)` | Analytic counterpart of `FiniteDifferenceTensor`: `AnalyticTensor(parameters, perturbation).compute_tensor(normalization, orbitals, gauge)` returns the electronic and nuclear parts of the AAT (`MAGNETIC_FIELD`, common or distributed origin) or VG APT (`VECTOR_POTENTIAL`). RHF, MP2, CID, CISD. The overlap is a sum of blocks by excitation level (reference, doubles-doubles and doubles normalization for every correlated method; singles-reference, reference-singles, singles-singles, doubles-singles, singles-doubles and singles normalization for CISD), each block with separate canonical and non-canonical term lists; the methods differ otherwise only in the amplitude response (MP2 direct, CID and CISD iterative). Terms marked `# TPD Contributor - Remove` sum to zero in total and are kept for a later density-based AAT |
| `freq.py` | `frequency` | Computes vibrational frequencies from position and/or momentum Hessians |
| `vcd.py` | `vcd`, `compute_distributed_origin_term()` | Combines Hessian + APTs + AATs (electronic and nuclear parts) to produce VCD spectral intensities; `compute_vcd_from_input(..., gauge)` refers a distributed-origin AAT to the coordinate origin with (1/4) eps Y P (Stephens 1987, Eqs. 26 and 31). The LGOI routine is common-origin only: the distributed-origin rotational strength has no origin dependence to remove (Eq. 30) |
| `integrals.py` | `one_electron_integral()`, `compute_phase_space_coupling()`, `compute_nuclear_masses()` | Manual (non-Psi4) computation of AO integrals (overlap, dipole, nabla, angular momentum, kinetic, potential); the basis-free phase-space coupling Gamma (Tao et al., JCP 162, 144111 (2025)) on a Psi4 DFT grid, returned as `PhaseSpaceCoupling` |
| `utils.py` | — | DIIS solvers, MO/SO integral transforms (`compute_F_MO`; `compute_ERI_MO(ERI_AO, C)`, the one AO-to-MO two-electron transform, returning `<pq|rs>`, used by the wavefunctions and `_setup_mo_basis`; `compute_F_SO(F_MO)`, `compute_ERI_SO(ERI_MO)`, `<pq|rs>` in and out), MO overlap and phase correction for finite differences, `total_energy()`, `get_slices()`, `line_shape()` (standalone Lorentzian broadening helper for users plotting spectra) |

### Typical VCD Calculation Flow

```python
# 1. Reference energy
E_list, T_list, C, basis = apyib.energy.energy(parameters)

# 2. Analytic Hessian
hess = apyib.analytic_hessian.EnergyHessian(parameters)
Hessian = hess.compute_hessian(apyib.perturbations.HESSIAN, orbitals='non-canonical')

# 3. Analytic length-gauge APTs (-d2E/dR dF, nuclear part included)
P_LG = hess.compute_hessian(apyib.perturbations.LENGTH_GAUGE_APT, orbitals='non-canonical')

# 4. Analytic AATs, electronic and nuclear parts (gauge='common-origin' or 'distributed-origin')
aats = apyib.analytic_tensors.AnalyticTensor(parameters, apyib.perturbations.MAGNETIC_FIELD)
I, J = aats.compute_tensor(orbitals='non-canonical')

# 5. VCD spectrum (pass gauge='distributed-origin' with a distributed-origin AAT)
vcd = apyib.vcd.vcd(parameters)
w, D_rr, R_rl = vcd.compute_vcd_from_input(Hessian, P_LG, I, J)
```

### Spin-Orbital vs. Spatial-Orbital

Methods suffixed `_SO` (e.g., `MP2_SO`, `CID_SO`, `CCSD_SO`) operate in the spin-orbital basis. The `utils.py` functions `compute_F_SO` and `compute_ERI_SO` transform from the MO basis. The non-`_SO` variants use the spatial (restricted) orbital basis.

### Coupled Cluster (CCSD)

`cc_wfn.solve_CCSD_SO(print_level=0, solving_lambda=False)` is a spin-orbital CCSD
solver validated against Psi4 to ~1e-13 for H2O2/STO-3G and H2O/6-31G*, with and
without frozen core (`test_027_CCSD_SO.py`).

The t and Lambda amplitudes are validated against CFOUR through their
phase-invariant norms, which is what survives differing MO sign conventions between
codes. For H2O2/STO-3G: `||T1_AA||` 0.0272672764 vs 0.0272672765, `||T2_AB||`
0.2611128380 vs 0.2611128386, `||L1_AA||` 0.0253522480 vs 0.0253522486, `||L2_AB||`
0.2534103541 vs 0.2534103541 -- all at CFOUR's own `CC_CONV=10` threshold. The ZMAT
needs `SYMMETRY=OFF` so CFOUR does not reorient the molecule, `PROP=FIRST_ORDER` to
run `xlambda`, and `PRINT=5` to print the norms; the first norms printed are the
initial guess (CFOUR also starts from `l = t`), so read the last set.

**Staging.** Spin-orbital CCSD (done) -> Lambda amplitudes (done) -> Lambda
intermediates (done) -> spin-adapted CCSD. The near-term goal is CCSD-level AATs
by finite difference, which is what the Lambda amplitudes are for.

**Structure.** The T residuals are factored into the one-particle intermediates
`F_ae`, `F_mi`, `F_me` and the two-particle `W_mnij`, `W_abef`, `W_mbej`, each built
by its own method so a caller can take only what it needs. `_residuals_SO` builds
them and returns both T residuals; the doubles residual folds onto representatives
carrying `P(i,j)` and `P(a,b)`. The Lambda residuals are factored the same way, with
`_lambda_residuals_SO` as the matching entry point.

Two conventions differ from the published forms and must not be "corrected":

- `F_ae` and `F_mi` keep the diagonal of `f`. The published `(1 - delta)` versions
  move that diagonal to the left-hand side and solve `t * D = RHS`; this solver
  evaluates the full residual and updates `t += r / D`, so dropping the diagonal
  would double-count it.
- `W_abef` carries no tau term. The quartic tau-tau contribution is routed entirely
  through `W_mnij`, whose tau term is `1/2` rather than `1/4`. Splitting it `1/4`
  and `1/4` is equally correct but costs `O(n^2 N^4)` against `O(n^4 N^2)`.

DIIS extrapolates on the amplitude increments `dt = r / D` (equivalently
`t_new - t_old`), not on the bare residual.

**Factoring bought little here, and will not buy much more.** `opt_einsum` already
reduces the unfactored residuals from N^8 to N^6 by finding the pairwise contraction
path itself -- measured N^6.0 with the path search on, N^7.2 with it off. The
intermediates are worth having because the Lambda and density equations are written
in terms of them, not for speed. The particle-particle ladder `<ab||cd> t_ij^cd` is
the most expensive term in any arrangement and is irreducible.

**Structural difference from the CI solvers.** The CC residuals carry no
`-E * t` term. The CC amplitude equations are projective (`0 = <Phi_ij^ab|H_bar|Phi_0>`)
rather than an eigenvalue problem, and the energy is evaluated separately from the
converged amplitudes. Carrying the `ci_wfn` habit across produces a subtly wrong
answer that still converges.

**Where the equations come from.** They are generated, not hand-derived:
`~/Documents/Notes/general_hessian/eq_generator/ccsd/fapy_input.py`, run under the
`fapy` conda env against the engine at `~/src/fapy`. That input file also derives
the Lambda and response-density equations, so no new derivation work is needed for
later stages. `~/Documents/Journal_Articles/DPD_Approach_to_CCSD.pdf` (Stanton) is
the reference for the standard intermediates, and
`~/Documents/Notes/ccsd_derivation/` carries the worked derivation of the factored
Lambda equations plus the scripts that verify it.

**Bra-ket index safety (important for magnetic-field work).** Two symmetries look
alike and behave differently:

- Antisymmetry, `<pq||rs> = -<pq||sr> = -<qp||rs>` -- holds for real and complex
  orbitals. Safe to use.
- Bra-ket pair exchange, `<pq||rs> = <rs||pq>`, and `f_pq = f_qp` -- **real orbitals
  only**. For complex orbitals the two orderings are complex conjugates, so applying
  these silently introduces a conjugation error.

This is invisible in the current tests, which all run in real arithmetic where the
wrong symmetry still gives the right number. It becomes wrong the moment `F_mag` is
switched on for finite-difference AATs. fapy models this distinction directly
(`_SYMMETRY_GENERATORS` vs `_HERMITIAN_SYMMETRY` in `canonicalize.py`) and
`Problem.symmetry` defaults to `"complex"`, so the generated equations are
bra-ket-safe by construction. Preserve that when transcribing: in `cc_wfn.py`,
`+1 f(a,i)` is written `F.swapaxes(0,1)[o_,v_]` (keeping `f_ai`) and the doubles
driver `+1 g(a,b,i,j)` is written `G.swapaxes(0,2).swapaxes(1,3)[o_,o_,v_,v_]`
(keeping `<ab||ij>`). Neither may be "simplified" to `F[o_,v_]` or `G[o_,o_,v_,v_]`.

When restructuring the residuals, verify elementwise against the current
implementation using random **complex** `t1`, `t2`, `F`, and `G` -- comparing energies
in real arithmetic will not catch a bra-ket inversion.

**Lambda amplitudes.** `solving_lambda=True` solves the Lambda equations from the
converged t amplitudes. `solve_CCSD_SO` always returns a fixed 5-tuple
`(E, t1, t2, l1, l2)`, with `0` sentinels when Lambda was not requested, and
`energy()` exposes them as `T_list[3]` and `T_list[4]`. `_run_post_hf` reads the flag
as `parameters.get('solve_lambda', False)`.

The Lambda residuals were generated from the fapy terms rather than transcribed, so
no hand-copying step stands between the generator and the code. The generated form is
45 singles terms and 32 doubles representatives carrying `P(k,l)` and `P(c,d)`; both
are now factored down to **11 contractions apiece** behind eight intermediates. Since
t is fixed, the equations are linear in Lambda, and every t-dependent intermediate is
a loop invariant that `_solve_lambda_SO` builds once before the iteration; only the
two `G` intermediates depend on Lambda and are rebuilt each cycle.

**Factored Lambda equations.** The derivation is
`~/Documents/Notes/ccsd_derivation/main.tex` (content in `theory.tex`), which works
each residual in four steps from the raw fapy output: restate, relabel and reorder,
collect behind each shared Lambda amplitude, substitute. Points that matter for the
implementation:

- **Six of the eight intermediates serve both residuals, read at different indices:**
  `F~_ea`, `F~_im`, `W~_eima`, `F_ia`, `G_om`, `G_ge`. The doubles reads them as
  `F~_eb`, `F~_jm`, `W~_ejmb`, `F_jb`, `G_mj`, `G_eb`. `W~_efma` and `W~_eimn` are
  singles-only; `W~_ijmn` and `W~_efab` are doubles-only.
- `F_ia` is the T-side `F_me` at `(i,a)`, and the code calls `_F_me_SO` for it rather
  than building a second object. `<mi||ea> = <im||ae>` is antisymmetry in both pairs,
  so this is safe for complex orbitals -- unlike bra-ket exchange.
- `W~_ijmn` and `W~_efab` carry `P(mn)` and `P(ef)`, **not** a factor of 2. The
  factor-2 form contracts to the same number, because the Lambda it meets is
  antisymmetric in those indices, but the stored tensor would then lack the symmetry
  of the block it represents. `W~_efma` and `W~_eimn` do carry explicit factor-2
  terms and are correspondingly *not* antisymmetric in their summed pair. That is
  transcribed as the document has it and is settled: do not antisymmetrize them, and
  do not assume the symmetry when reusing them elsewhere.
- The two G terms in the doubles read `<mi||ab> (G_mj - sum_e t_m^e l_j^e)`. The
  `t1*l1` piece is deliberately left outside `G`. Folding it in is legitimate, but
  the augmented `G` leaves `sum <oi||ga> t_o^e t_m^g l_m^e` on the singles side at
  twice the size of the one `W~_eima` term available to absorb it, and both G terms
  want that same term -- so a merged `G` costs extra terms rather than saving any.
- The document's derivation is verified numerically against the generated equation in
  **complex** arithmetic by `~/Documents/Notes/ccsd_derivation/verify/` (see its
  README). The code is verified against the generated equation the same way, by
  `test_028`. Re-run both after editing either the document or the transcription.

Index letters in the code follow the document: the singles residual is written over
free `i` (occupied) and `a` (virtual), the doubles over `i,j` and `a,b`, with `m,n,o`
and `e,f,g` as dummies.

The Lambda drivers are `f_kc` and `<kl||cd>` -- the bra-ket transposes of the T
drivers `f_ai` and `<ab||ij>`, because Lambda projects from the left. In real
arithmetic these are the same numbers, so writing one with the T orientation passes
every real test and fails the moment `F_mag` is on.

`solve_lambda` is deliberately **not** in `config._OPTIONAL_DEFAULTS`. The parameter
dict describes the system being solved (Hamiltonian, fields, basis) plus universal
convergence criteria; `solve_lambda` selects which results are returned and is
specific to both the wavefunction and the property. `validate_parameters` does not
reject unknown keys, so the flag works while staying absent from every parameter
dict that has no use for it. Always read it with `.get`, never by direct indexing.

Note that `fin_diff_tensors.py` normalizes with `N = 1/sqrt(t0^2 + <t1|t1> + (1/4)<t2|t2>)`, a
CI-style intermediate normalization. CCSD is not normalized that way -- its density
is the non-Hermitian `(1 + Lambda) e^-T ... e^T` form -- so the FD AAT code will need
a CC-specific branch rather than reusing that expression.

### Velocity-Gauge APTs

Velocity-gauge (VG) atomic polar tensors are available for RHF, MP2, CID, and CISD via two
independent routes, which agree to ~3e-7 on H2O/STO-3G (finite-difference truncation limit):

- **Analytic:** `analytic_tensors.AnalyticTensor(parameters, VECTOR_POTENTIAL).compute_tensor(normalization, orbitals)` for RHF, MP2, CID, and CISD
- **Finite difference:** `fin_diff_tensors.FiniteDifferenceTensor` with `perturbations.VECTOR_POTENTIAL`, driven by `fin_diff.compute_displaced_wavefunctions(VECTOR_POTENTIAL, nuc_pert_strength, field_pert_strength)`

The momentum perturbation is applied in `hamiltonian.py` as `-1j * F_mom[alpha] * mints.ao_nabla()[alpha]`,
selected by the `F_mom` parameter.

VG APTs are structurally close to AATs but differ in several places worth remembering when
editing either:

| | AAT | VG APT |
|---|---|---|
| Operator | angular momentum, `-0.5 * ao_angular_momentum()` | nabla, `-ao_nabla()` (no 1/2) |
| Prefactor | `1/(4 * nuc * mag)` (overlap prefactor 1) | `1/(2 * nuc * mom)` (overlap prefactor 2, from `-2ie hbar/m` in the definition) |
| Nuclear term | `1/4 eps_{alpha beta gamma} R_{lambda gamma} Z_lambda` (origin-dependent) | `Z_lambda delta_{alpha beta}` |
| `dERI_dA` | pure orbital rotation | pure orbital rotation (no skeleton ERI for the field perturbation) |

Both are imaginary perturbations (`ORBITAL_RESPONSE['F_mag']`, `['F_mom']`); the solver derives the real/imaginary form from that,
so no signs are passed. `_solve_cphf` takes F^alpha as dH/d alpha (its imaginary part for an imaginary perturbation).
Every perturbation takes its F^alpha from `_skeleton_derivatives`, which follows hamiltonian.py: dH/dE = -mu,
Im dH/dB = +(1/2)(L + eps R_O nabla), Im dH/dA = -nabla, Im dH/dP = -Gamma/M. No tensor contraction carries a
compensating sign; the VG APT returns `2 * APT + N` (overlap prefactor 2) and the LG APT is `-d2E/dR dE`.

### Phase Correction

Finite-difference AAT calculations require phase alignment of MO coefficients across displaced geometries. `utils.compute_phase()` and `utils.compute_mo_overlap()` handle this. The `attic/` directory keeps `analytic.py`, the legacy analytic Hessian/AAT code.

### Test Data

`apyib/tests/conftest.py` runs `psi4.core.clean()` before every test: Psi4 keeps scratch files between calculations in one process, and a stale one fails a later Psi4 calculation (PSIO_ERROR 18) depending on which tests pytest-xdist puts in the same worker.

Molecular geometries are stored in `apyib/data/molecules.py` as a `moldict` dictionary (Psi4 format strings). Tests import them via `from ..data.molecules import *`. Tests compare against Psi4 reference values and hardcoded literature values.

CCSD coverage lives in `test_027_CCSD_SO.py` (6 tests: H2O2/STO-3G and H2O/6-31G*, each with frozen core on and off, against live Psi4 plus hardcoded references; a check that the `cc_wfn` solver and the `energy()` dispatch agree; and a complex-arithmetic antisymmetry check on the doubles residual).

Lambda coverage lives in `test_028_CCSD_Lambda_SO.py` (10 tests: residual drivers, doubles antisymmetry, and linearity in Lambda, all in complex arithmetic; the factored residuals matching the generated unfactored form elementwise; `F_ia` being the T-side `F_me`; `W~_ijmn` and `W~_efab` carrying their block antisymmetry; converged Lambda annihilating its residuals with frozen core on and off; that requesting Lambda leaves the energy and t amplitudes untouched; and that the iteration converges without DIIS).

The generated unfactored residuals are kept in that test file as
`_generated_lambda_singles` / `_generated_lambda_doubles`. They are the oracle for the
factored implementation and share no algebra with it, so they are not dead code. That last test exists because DIIS extrapolates to where the error vector vanishes regardless of the step it is given, so a wrong update still reaches the right answer with DIIS on and diverges without it.

The analytic RHF, MP2, CID, and CISD tensors are covered by `test_033_analytic_tensors.py`: the AAT and VG APT against finite difference (canonical and non-canonical, frozen core on and off, the correlated methods with full and intermediate normalization), the canonical CID and CISD tensors on H2O2 (no symmetry, so terms that vanish for H2O are tested) against the LU finite difference at a step of 1e-6, the CID and CISD amplitude responses converging to the same tensor without DIIS, the distributed-origin AAT against finite differences with the origin on each atom (the finite-difference nuclear part checked by hand against 1/4 eps (R - R_A) Z), the exact origin shift I^common = I^DO + (1/4) eps Y P^VG (electronic and nuclear), the shift term by hand, `vcd.py` giving the same rotational strengths in both gauges, and the raises.

Finite-difference AAT coverage lives in `test_011_AAT.py` (including the LU routes, for the VG APT too), `test_012_AAT_SO.py`, and `test_013_AAT_parallel.py`; `test_029_perturbations.py` checks the nuclear terms by hand.

The energy-derivative driver is covered by `test_030_fin_diff_energy_derivatives.py`: stencil tests against a known quadratic energy (exact derivatives, including the distributed-origin rows), the displaced-state energies keeping their type (float64 for a real calculation, complex128 in a magnetic field with an imaginary part at rounding), `displace`, `EnergyDerivative` and the driver's errors, plus the nuclear gradient (driver and displaced states) against Psi4, the magnetic-field gradient (zero by time reversal), the momentum Hessian against the analytic one, and recorded regression values for the phase-space AATs (no independent route exists for those).

The two-electron transform is covered by `test_039_eri_transform.py` (identity orbitals give the AO integrals reordered; complex orbitals against the definition; the SCF energy from the MO integrals; real-orbital symmetries; the active block; the spin-orbital integrals and Fock matrix by hand; <pp||rs> = 0).

The convergence criteria are covered by `test_038_convergence.py` (`ConvergenceError`'s report; the correlated thresholds and their defaults; every solver raising: SCF, CID, CISD, their SO forms, CCSD, Lambda, the analytic CID and CISD responses; a real norm for complex amplitudes; the SCF untouched by the correlated thresholds).

The optional fields are covered by `test_037_optional_fields.py` (`get_field`; a field left out, None, or zero building the same Hamiltonian term by term; energies, `displace`, the finite-difference dipole and the analytic zero-field check without any field keys).

The frequencies are covered by `test_036_frequency.py` (H2O2/STO-3G at its RHF minimum against Psi4's harmonic frequencies).

The analytic energy first derivatives are covered by `test_035_energy_gradient.py` (the nuclear gradient and dipole against Psi4 for H2O/STO-3G and H2O2/6-31G*, and against finite difference; the nuclear parts by hand; the imaginary gradients zero, against finite difference, and their skeleton terms vanishing with nonzero integral derivatives; frozen core; the raises).

The analytic energy second derivatives are covered by `test_034_energy_hessian.py` (frozen core and the orbital choice leaving the Hessian and LG APT unchanged, the nuclear second derivative by hand, the reversed pair giving the transpose, the polarizability against finite difference extrapolated to zero step; the element formula against eq:d2E_general in complex arithmetic, real and GIAO-like imaginary; the phase-space AAT against finite difference, also from a shifted gauge origin; the momentum Hessian against finite difference, its electronic part with a large step (0.2); the P,P and P,H nuclear terms by hand; the real-imaginary pairs being zero and their electronic terms cancelling with the code's own responses; the raises), with the recorded Hessians in `test_014` and the Gaussian LG APTs in `test_022` (whose canonical NH3 tests check the degeneracy raise).

The CPHF solver is covered by `test_032_cphf.py`: its output against the master equation of
`general_hessian_theory.tex` (eq:cphf_general) written in complex arithmetic, for a real basis-dependent (nuclear) and an
imaginary (magnetic) perturbation, canonical and non-canonical, frozen core on and off; orthonormality; the dependent
pairs keeping the Fock matrix diagonal; the `ORBITAL_RESPONSE` table; the orbital Hessian shared by kind; the raises
(basis dependence mismatched, GIAO, complex reference, a degenerate dependent pair: NH3 canonical raises, non-canonical solves); and the parallel fill. The builders are covered there too:
each field's skeleton derivative against the central difference of `H.V` from hamiltonian.py (electric, magnetic at
the common and a displaced origin, vector potential, nuclear momentum); the nuclear skeleton against Psi4's integral
derivatives; `_fock_derivative` against the complex formula (and its occupied-virtual block vanishing);
`_eri_derivative` against the complex formula for an arbitrary U; and the builders' raises.

The phase-space Hamiltonian is covered by `test_031_phase_space_hamiltonian.py`: nuclear masses and `T_nuc` against literature masses, the `-i P.Gamma/M` term in `V`, zero momentum leaving `V` untouched, and Gamma's antisymmetry, Gamma-tilde relation, and three sum rules: `sum_A Gamma'_A = -nabla` (Eq. 30), `sum_A Gamma''_A = 0` (Eq. 31), and `sum_A R_A x Gamma_A = -r x nabla` (rigid rotation; Psi4's `ao_angular_momentum` is `-<m|r x nabla|n>`); and the nuclear magnetic moment term `-m^n.B` in `E_nuc` by hand, vanishing with either P or B alone and measured from the gauge origin. Since that term, the finite-difference phase-space AAT carries Duston's nuclear part Z/(2M) eps R (Eq. 58), checked in test_030 as the recorded electronic values plus that derived term. Gamma carries the sign of the derivative coupling `<m|d/dR_A|n>`; converting the phase-space AAT `d<m>/dP` to Stephens's AAT takes `+M/2` (Duston et al., JCTC 20, 7904 (2024), Eq. 90 with Stephens, J. Phys. Chem. 91, 1712 (1987), Eqs. 8-9).

**Phase space.** There is no phase-space switch: a nonzero `P_nuc` adds the coupling, like a field. The Gamma^2 term is left out, as in Tao et al., JCP 161, 204107 (2024), p. 4, for the basis-free Gamma. The atomic-orbital Gamma is archived in `attic/phase_space_atomic_orbital.py`.

VG APT coverage lives in `test_012_VG_APT_FD.py` (finite difference), `test_014_VG_APT_parallel.py` (parallel driver), and `test_024/025/026_{MP2,CID,CISD}_VG_APT.py` (analytic, 8 cases each: H2O2/STO-3G and H2O/6-31G*, canonical/non-canonical x frozen-core on/off).

Tests marked `@pytest.mark.slow` (currently `test_023_VCD.py` and `test_015–017` analytic Hessian stubs) are excluded from the default CI run and must be opted-in explicitly (`-m slow`).

### Developer Notes

`docs/developer_notes.md` contains diagnostic and verification snippets that are intentionally kept out of production code: the SCF energy/density cross-checks removed from `hf_wfn.py`, and the CISD AAT component cross-check that was removed from `analytic_aats.py`. Consult it when debugging those subsystems.
