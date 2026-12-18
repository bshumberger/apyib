""" Contains integrals."""

from dataclasses import dataclass

import psi4
import numpy as np
import opt_einsum as oe
import scipy.linalg as la
import math

def one_electron_integral(parameters, integral_type = 'overlap', spherical_transform=True):
    """Compute a one-electron AO integral from scratch (without Psi4 MintsHelper).

    Parameters
    ----------
    parameters : dict
        Calculation parameters; must include ``'geom'`` and ``'basis'``.
    integral_type : {'overlap', 'dipole', 'nabla', 'angular momentum', 'kinetic', 'potential'}
        Type of integral to compute.
    spherical_transform : bool
        Spherical-harmonic transform flag.  Currently only ``False`` is
        supported (Cartesian Gaussians only).

    Returns
    -------
    ndarray
        AO integral matrix (or list of matrices for vector integrals).

    Raises
    ------
    Exception
        If ``integral_type`` is not recognised or spherical transforms are
        requested.
    """
    # Function for calculating the AO basis overlap integrals.
    if integral_type != 'overlap' and integral_type != 'dipole' and integral_type != 'nabla' and integral_type != 'angular momentum' and integral_type != 'kinetic' and integral_type != 'potential':
        raise Exception("Integral type not supported. Supported one-electron integrals include overlap, dipole, nabla, angular momentum, kinetic, and potentital energy integrals.")
    if spherical_transform == True:
        raise Exception("Spherical transforms are not currently implemented.")

    # Setting up molecule, basis sets, and other parameters.
    mol = psi4.geometry(parameters['geom'])

    psi4.set_options({'basis': parameters['basis']})
    basis = psi4.core.BasisSet.build(mol, quiet=True)

    natom = mol.natom()
    R = mol.geometry().np
    COM = mol.center_of_mass()
    C = np.array([0.0,0.0,0.0]) #np.array([COM[0], COM[1], COM[2]]) #np.array([0.0,0.0,0.0])

    nshells = basis.nshell()
    nao = basis.nao()

    # Starting the loops over shells and primitives.
    if integral_type == 'overlap' or integral_type == 'potential':
        S = np.zeros((nao, nao))
    elif integral_type == 'dipole' or integral_type == 'kinetic' or integral_type == 'nabla' or integral_type == 'angular momentum':
        S = np.zeros((3, nao, nao))
    # Creating shell object and getting the basis function index, angular momentum, number of primitives, and center associated with shell "a".
    for a in range(nshells):
        shell_a = basis.shell(a)
        idx_a = shell_a.function_index
        ang_a = shell_a.am
        nprim_a = shell_a.nprimitive
        nfunc_a = shell_a.ncartesian
        A = R[shell_a.ncenter]

        # Creating shell object and getting the basis function index, angular momentum, number of primitives, and center associated with shell "b".
        for b in range(nshells):
            shell_b = basis.shell(b)
            idx_b = shell_b.function_index
            ang_b = shell_b.am
            nprim_b = shell_b.nprimitive
            nfunc_b = shell_b.ncartesian
            B = R[shell_b.ncenter]

            #print("AM A:", ang_a, "AM B:", ang_b, "BF Index A:", idx_a, "BF Index A:", idx_b)
            R_AB = A - B
            # Setting coefficient and exponent variables for primative "pa" on shell "a".
            for pa in range(nprim_a):
                coeff_a = shell_a.coef(pa)
                exp_a = shell_a.exp(pa)

                # Setting coefficient and exponent variables for primative "pb" on shell "b".
                for pb in range(nprim_b):
                    coeff_b = shell_b.coef(pb)
                    exp_b = shell_b.exp(pb)

                    # Building required components for the initial spherical gaussian and recurrence relations.
                    p = exp_a + exp_b
                    mu = (exp_a * exp_b) / p
                    P = (exp_a * A + exp_b * B) / p
                    R_PA = P - A
                    R_PB = P - B

                    if integral_type == 'overlap' or integral_type == 'dipole' or integral_type == 'kinetic' or integral_type == 'nabla' or integral_type == 'angular momentum':
                        if integral_type == 'overlap':
                            size_a = ang_a + 1
                            size_b = ang_b + 1
                        if integral_type == 'dipole':
                            size_a = ang_a + 2
                            size_b = ang_b + 1
                        if integral_type == 'nabla':
                            size_a = ang_a + 1
                            size_b = ang_b + 2
                        if integral_type == 'angular momentum':
                            size_a = ang_a + 2
                            size_b = ang_b + 2
                        if integral_type == 'kinetic':
                            size_a = ang_a + 1
                            size_b = ang_b + 3
                        S_ = np.zeros((3, size_a, size_b))
                        # Looping over cartesian directions.
                        for alpha in range(3):
                            # Solving for the initial overlap quantity.
                            S_[alpha][0][0] = np.sqrt(math.pi / p) * math.exp(-mu * R_AB[alpha]**2)

                            # Solving the vertical recurrence. Note that if i = 0, the second term is zero by multiplication.
                            for i in range(size_a-1):
                                S_[alpha][i+1][0] = R_PA[alpha] * S_[alpha][i][0] + (1 / (2 * p)) * (i * S_[alpha][max(i-1, 0)][0])

                            # Solving the horizontal recurrence. Note that if i = 0 and/or j = 0, the second and/or third terms zero are zero.
                            for i in range(size_a):
                                for j in range(size_b-1):
                                    S_[alpha][i][j+1] = R_PB[alpha] * S_[alpha][i][j] + (1 / (2 * p)) * (i * S_[alpha][i-1][j] + j * S_[alpha][i][j-1])

                        # Looping over angular momenta to deal with the cartesian direction of non-spherical gaussians.
                        # For example, the d-type orbitals will have xx, xy, xz, yy, yz, and zz where the angular
                        # momentum is distributed over the different Cartesian directions. The loops over angular
                        # momenta allow for the different components to be accounted for in the overlap since the
                        # index function only takes you to the first component in the shell.
                        count_a = 0
                        for i_a in range(ang_a+1):
                            for j_a in range(i_a+1):
                                x_a = ang_a - i_a
                                y_a = i_a - j_a
                                z_a = j_a
                                count_b = 0
                                for i_b in range(ang_b+1):
                                    for j_b in range(i_b+1):
                                        x_b = ang_b - i_b
                                        y_b = i_b - j_b
                                        z_b = j_b
                                        if integral_type == 'overlap':
                                            S[idx_a + count_a][idx_b + count_b] += coeff_a * coeff_b * S_[0][x_a][x_b] * S_[1][y_a][y_b] * S_[2][z_a][z_b]
                                        if integral_type == 'dipole':
                                            S[0][idx_a + count_a][idx_b + count_b] += coeff_a * coeff_b * (S_[0][x_a+1][x_b] + (A[0] - C[0]) * S_[0][x_a][x_b]) * S_[1][y_a][y_b] * S_[2][z_a][z_b]
                                            S[1][idx_a + count_a][idx_b + count_b] += coeff_a * coeff_b * S_[0][x_a][x_b] * (S_[1][y_a+1][y_b] + (A[1] - C[1]) * S_[1][y_a][y_b]) * S_[2][z_a][z_b]
                                            S[2][idx_a + count_a][idx_b + count_b] += coeff_a * coeff_b * S_[0][x_a][x_b] * S_[1][y_a][y_b] * (S_[2][z_a+1][z_b] + (A[2] - C[2]) * S_[2][z_a][z_b])
                                        if integral_type == 'nabla':
                                            S[0][idx_a + count_a][idx_b + count_b] += coeff_a * coeff_b * (x_b * S_[0][x_a][x_b-1] - 2.0 * exp_b * S_[0][x_a][x_b+1]) * S_[1][y_a][y_b] * S_[2][z_a][z_b]
                                            S[1][idx_a + count_a][idx_b + count_b] += coeff_a * coeff_b * S_[0][x_a][x_b] * (y_b * S_[1][y_a][y_b-1] - 2.0 * exp_b * S_[1][y_a][y_b+1]) * S_[2][z_a][z_b]
                                            S[2][idx_a + count_a][idx_b + count_b] += coeff_a * coeff_b * S_[0][x_a][x_b] * S_[1][y_a][y_b] * (z_b * S_[2][z_a][z_b-1] - 2.0 * exp_b * S_[2][z_a][z_b+1])
                                        if integral_type == 'kinetic':
                                            S[0][idx_a + count_a][idx_b + count_b] += coeff_a * coeff_b * (x_b * (x_b - 1.0) * S_[0][x_a][x_b-2] - 2.0 * exp_b * x_b * S_[0][x_a][x_b] - 2.0 * exp_b * (x_b + 1) * S_[0][x_a][x_b] + 4.0 * exp_b**2 * S_[0][x_a][x_b+2]) * S_[1][y_a][y_b] * S_[2][z_a][z_b]
                                            S[1][idx_a + count_a][idx_b + count_b] += coeff_a * coeff_b * S_[0][x_a][x_b] * (y_b * (y_b - 1) * S_[1][y_a][y_b-2] - 2.0 * exp_b * y_b * S_[1][y_a][y_b] - 2.0 * exp_b * (y_b + 1) * S_[1][y_a][y_b] + 4.0 * exp_b**2 * S_[1][y_a][y_b+2]) * S_[2][z_a][z_b]
                                            S[2][idx_a + count_a][idx_b + count_b] += coeff_a * coeff_b * S_[0][x_a][x_b] * S_[1][y_a][y_b] * (z_b * (z_b - 1) * S_[2][z_a][z_b-2] - 2.0 * exp_b * z_b * S_[2][z_a][z_b] - 2.0 * exp_b * (z_b + 1) * S_[2][z_a][z_b] + 4.0 * exp_b**2 * S_[2][z_a][z_b+2])
                                        if integral_type == 'angular momentum':
                                            S[0][idx_a + count_a][idx_b + count_b] += coeff_a * coeff_b * S_[0][x_a][x_b] * ((S_[1][y_a+1][y_b] + (A[1] - C[1]) * S_[1][y_a][y_b]) * (z_b * S_[2][z_a][z_b-1] - 2.0 * exp_b * S_[2][z_a][z_b+1]) - (S_[2][z_a+1][z_b] + (A[2] - C[2]) * S_[2][z_a][z_b]) * (y_b * S_[1][y_a][y_b-1] - 2.0 * exp_b * S_[1][y_a][y_b+1]))
                                            S[1][idx_a + count_a][idx_b + count_b] += coeff_a * coeff_b * S_[1][y_a][y_b] * ((S_[2][z_a+1][z_b] + (A[2] - C[2]) * S_[2][z_a][z_b]) * (x_b * S_[0][x_a][x_b-1] - 2.0 * exp_b * S_[0][x_a][x_b+1]) - (S_[0][x_a+1][x_b] + (A[0] - C[0]) * S_[0][x_a][x_b]) * (z_b * S_[2][z_a][z_b-1] - 2.0 * exp_b * S_[2][z_a][z_b+1]))
                                            S[2][idx_a + count_a][idx_b + count_b] += coeff_a * coeff_b * S_[2][z_a][z_b] * ((S_[0][x_a+1][x_b] + (A[0] - C[0]) * S_[0][x_a][x_b]) * (y_b * S_[1][y_a][y_b-1] - 2.0 * exp_b * S_[1][y_a][y_b+1]) - (S_[1][y_a+1][y_b] + (A[1] - C[1]) * S_[1][y_a][y_b]) * (x_b * S_[0][x_a][x_b-1] - 2.0 * exp_b * S_[0][x_a][x_b+1]))
                                        count_b += 1
                                count_a += 1

                    elif integral_type == 'potential':
                        m_max = ang_a + ang_b
                        prefactor = (2.0 * math.pi / p) * math.exp(-mu * np.dot(R_AB, R_AB))
                        for N in range(natom):
                            Z_C = mol.Z(N)
                            C = R[N]
                            R_PC = P - C
                            T = p * np.dot(R_PC, R_PC)
                            F = np.zeros(m_max + 1)
                            if T < 1e-15:
                                for m in range(m_max + 1):
                                    F[m] = 1.0 / (2 * m + 1)
                            else: 
                                F[0] = math.sqrt(math.pi / T) * math.erf(math.sqrt(T)) / 2.0
                                exp_T = math.exp(-T)
                                for m in range(m_max):
                                    F[m + 1] = ((2 * m + 1) * F[m] - exp_T) / (2 * T)
                            #print(F)

                            count_a = 0
                            for i_a in range(ang_a+1):
                                for j_a in range(i_a+1):
                                    x_a = ang_a - i_a
                                    y_a = i_a - j_a
                                    z_a = j_a
                                    count_b = 0
                                    for i_b in range(ang_b+1):
                                        for j_b in range(i_b+1):
                                            x_b = ang_b - i_b
                                            y_b = i_b - j_b
                                            z_b = j_b
                                            S[idx_a + count_a][idx_b + count_b] += -Z_C * coeff_a * coeff_b * F[0] * prefactor
                                            count_b += 1
                                    count_a += 1

    if integral_type == 'dipole' or integral_type == 'angular momentum':
        S *= -1.0
    if integral_type == 'kinetic':
        S = -0.5 * oe.contract('abc->bc', S)

    return S

    # Note: The recurrence should target an angular momentum component within that particular primative.
    # So for every primative, you will calculate S_00 then from there calculate the angular momentum of
    # the shell you are in.


def compute_nuclear_masses(molecule):
    """Return the nuclear masses in units of the electron mass.

    Parameters
    ----------
    molecule : psi4.core.Molecule
        Molecule, including any isotopic substitutions.

    Returns
    -------
    ndarray, shape (natom,)
        Nuclear masses [m_e].
    """
    _me = psi4.qcel.constants.get("electron mass") # kg
    _na = psi4.qcel.constants.get("Avogadro constant") # 1/mol
    _u = 1/(1000 * _na) # kg
    _, M, _, _, _ = molecule.to_arrays()
    return np.array(M / (_me / _u))


@dataclass
class PhaseSpaceCoupling:
    """The basis-free electron translation and rotation factors coupling nuclear momentum to the electrons.

    Attributes
    ----------
    Gamma : ndarray, shape (natom, 3, nbf, nbf)
        Gamma_A = Gamma'_A + Gamma''_A in the AO basis (Tao et al., J. Chem. Phys. 162, 144111 (2025), Eq. 27).
    Gamma_translation : ndarray, shape (natom, 3, nbf, nbf)
        Electron translation factor Gamma'_A (Eq. 33).
    Gamma_rotation : ndarray, shape (natom, 3, nbf, nbf)
        Electron rotation factor Gamma''_A (Eq. 37).
    Gamma_tilde : ndarray, shape (natom, 3, nbf, nbf)
        Solution of (Gamma_tilde S + S Gamma_tilde) / 2 = Gamma.
    zeta_tilde : ndarray, shape (natom, 3, nbf, nbf)
        Second derivative coupling -Gamma_tilde S Gamma_tilde, the Gamma^2 term. Not added to the Hamiltonian.
    masses : ndarray, shape (natom,)
        Nuclear masses [m_e].

    Notes
    -----
    Open question (2026-12-18): the Theta p and Theta L integrals are transposed before antisymmetrizing ("to match
    Titouan's results"), which multiplies Gamma by -1 relative to Eq. 33; sum_A Gamma'_A comes out as +nabla rather
    than the -nabla of Eq. 30. See CLAUDE-CURRENT.md.
    """
    Gamma: np.ndarray
    Gamma_translation: np.ndarray
    Gamma_rotation: np.ndarray
    Gamma_tilde: np.ndarray
    zeta_tilde: np.ndarray
    masses: np.ndarray


def compute_phase_space_coupling(parameters, molecule, basis_set, S):
    """Compute the basis-free phase-space coupling Gamma on a numerical grid.

    Parameters
    ----------
    parameters : dict
        Calculation parameters. Required: 'spherical_grid_points', 'radial_grid_points', 'grid_pruning_scheme'.
        Optional: 'ps_bf_partitioning_prefactor' ('charge' (default), 'mass', or 'equal'),
        'ps_bf_locality_factor(beta)' (default 9.0), 'ps_bf_partitioning_factor(sigma)' (default 2.0).
    molecule : psi4.core.Molecule
        Molecule at which Gamma is evaluated.
    basis_set : psi4.core.BasisSet
        AO basis.
    S : ndarray, shape (nbf, nbf)
        AO overlap matrix.

    Returns
    -------
    PhaseSpaceCoupling

    Notes
    -----
    Space partitioning Theta_A (Eqs. 28, 29), Gamma' (Eq. 33), and Gamma'' (Eqs. 35, 37, 38, 41, 46) of Tao et al.,
    J. Chem. Phys. 162, 144111 (2025). The integrals over Theta are evaluated on a Psi4 DFT grid.
    """
    natom = molecule.natom()

    #t0 = time.time()
    # Set Psi4 options for building the grid.
    psi4.set_options({'dft_spherical_points': parameters['spherical_grid_points']})
    psi4.set_options({'dft_radial_points': parameters['radial_grid_points']})
    psi4.set_options({'dft_pruning_scheme': parameters['grid_pruning_scheme']})

    basis = basis_set #psi4.core.BasisSet.build(mol, "ORBITAL", "cc-pvtz")
    nbf = basis.nbf()

    # --- Step 1: Build the grid infrastructure ---
    # Psi4 builds DFT grids through VBase, which requires a
    # density functional. We use SVWN (a simple LDA functional)
    # as a dummy — we only care about the grid, not the functional.
    sup = psi4.driver.dft.build_superfunctional("SVWN", True)[0]
    Vpot = psi4.core.VBase.build(basis, sup, "RV")
    Vpot.initialize()

    # --- Step 2: Build the basis function evaluator ---
    # RKSFunctions evaluates basis functions (and optionally their
    # gradients) at grid points. It needs three things:
    #   - the basis set
    #   - the max number of points in any single block
    #   - the total number of basis functions
    nblocks = Vpot.nblocks()
    npoints_max = max(Vpot.get_block(b).npoints() for b in range(nblocks))
    point_func = psi4.core.RKSFunctions(basis, npoints_max, nbf)

    # set_ansatz controls what Psi4 computes at each grid point:
    #   0 = LDA:  only basis function values (PHI)
    #   1 = GGA:  values + first derivatives (PHI, PHI_X, PHI_Y, PHI_Z)
    #   2 = meta: values + first and second derivatives
    point_func.set_ansatz(1)

    # set_deriv is redundant with set_ansatz but explicitly requests
    # the derivative level for the basis functions themselves.
    point_func.set_deriv(1)

    # set_pointers gives the evaluator a density matrix. We pass a
    # zero matrix because we do not need density-dependent quantities —
    # we only want the raw basis function values and gradients.
    D_zero = psi4.core.Matrix(nbf, nbf)
    point_func.set_pointers(D_zero)

    # --- Step 3: Loop over blocks and collect everything ---
    # Psi4 organizes grid points into "blocks" of spatially nearby
    # points. Within each block, only a subset of basis functions
    # are nonzero (those centered on nearby atoms). This is the
    # "extent screening" that makes DFT integration efficient.
    #
    # For each block, functions_local_to_global() returns the indices
    # of the basis functions that are nonzero in that block. The
    # arrays returned by basis_values() use this LOCAL indexing.

    all_coords = []
    all_weights = []
    all_phi = []
    all_phi_x = []
    all_phi_y = []
    all_phi_z = []

    for b in range(nblocks):
        block = Vpot.get_block(b)
        npts_b = block.npoints()

        # Grid point coordinates (in bohr) and integration weights.
        x = np.array(block.x())
        y = np.array(block.y())
        z = np.array(block.z())
        w = np.array(block.w())
        all_coords.append(np.column_stack([x, y, z]))
        all_weights.append(w)

        # Evaluate basis functions and gradients at this block's points.
        point_func.compute_points(block)

        # functions_local_to_global maps local index -> global basis index.
        # Example: if lto = [0, 3, 7], then local column 0 in the PHI
        # array corresponds to global basis function 0, local column 1
        # corresponds to global basis function 3, etc.
        lto = block.functions_local_to_global()
        nlocal = len(lto)

        # Extract the values. The arrays have shape (npoints_max, nlocal)
        # but only the first npts_b rows contain data for this block.
        phi_block   = np.array(point_func.basis_values()["PHI"])[:npts_b, :nlocal]
        phi_x_block = np.array(point_func.basis_values()["PHI_X"])[:npts_b, :nlocal]
        phi_y_block = np.array(point_func.basis_values()["PHI_Y"])[:npts_b, :nlocal]
        phi_z_block = np.array(point_func.basis_values()["PHI_Z"])[:npts_b, :nlocal]

        # Scatter the local arrays into full-size (npts_b, nbf) arrays.
        # Basis functions not in lto are zero at all points in this block.
        phi_full   = np.zeros((npts_b, nbf))
        phi_x_full = np.zeros((npts_b, nbf))
        phi_y_full = np.zeros((npts_b, nbf))
        phi_z_full = np.zeros((npts_b, nbf))
        for i_local, i_global in enumerate(lto):
            phi_full[:, i_global]   = phi_block[:, i_local]
            phi_x_full[:, i_global] = phi_x_block[:, i_local]
            phi_y_full[:, i_global] = phi_y_block[:, i_local]
            phi_z_full[:, i_global] = phi_z_block[:, i_local]

        all_phi.append(phi_full)
        all_phi_x.append(phi_x_full)
        all_phi_y.append(phi_y_full)
        all_phi_z.append(phi_z_full)

    # --- Step 4: Concatenate blocks into flat arrays ---
    coords  = np.vstack(all_coords)    # shape (npts_total, 3)
    weights = np.concatenate(all_weights)  # shape (npts_total,)
    phi     = np.vstack(all_phi)       # shape (npts_total, nbf)
    phi_x   = np.vstack(all_phi_x)    # shape (npts_total, nbf)
    phi_y   = np.vstack(all_phi_y)    # shape (npts_total, nbf)
    phi_z   = np.vstack(all_phi_z)    # shape (npts_total, nbf)

    npts_total = len(weights)
    #print(f"Grid points: {npts_total}, Basis functions: {nbf}")

    ## Testing numerical evaluation with overlap integrals.
    #mints = psi4.core.MintsHelper(basis)
    #S_analytic = mints.ao_overlap().np
    #S_numerical = np.einsum('g,gm,gn->mn', weights, phi, phi)
    #max_error = np.max(np.abs(S_analytic - S_numerical))
    #print("Analytic AO Overlap Matrix:")
    #print(S_analytic)
    #print("Numerical AO Overlap Matrix:")
    #print(S_numerical)

    ## Checking to see if Psi4 integrals include a minus sign on nabla.
    #mints = psi4.core.MintsHelper(basis)
    #nabla_analytic = mints.ao_nabla()
    #for z in range(3):
    #    nabla_analytic[z] = nabla_analytic[z].np
    #nabla_x_numerical = oe.contract('g,gm,gn->mn', weights, phi, phi_x)
    #nabla_y_numerical = oe.contract('g,gm,gn->mn', weights, phi, phi_y)
    #nabla_z_numerical = oe.contract('g,gm,gn->mn', weights, phi, phi_z)
    #nabla_error_x = nabla_analytic[0] - nabla_x_numerical
    #nabla_error_y = nabla_analytic[1] - nabla_y_numerical
    #nabla_error_z = nabla_analytic[2] - nabla_z_numerical
    #print("Analytic AO Nabla X Error:")
    #print(nabla_error_x)
    #print("Analytic AO Nabla Y Error:")
    #print(nabla_error_y)
    #print("Analytic AO Nabla Z Error:")
    #print(nabla_error_z)
    ## Conclusion: No sign on nabla integrals.

    ## Checking to see if Psi4 integrals include a minus sign on angular momentum.
    #mints = psi4.core.MintsHelper(basis)
    #am_analytic = mints.ao_angular_momentum()
    #for z in range(3):
    #    am_analytic[z] = am_analytic[z].np
    #am_x_numerical = -(oe.contract('g,gm,g,gn->mn', weights, phi, coords[:,1], phi_z) - oe.contract('g,gm,g,gn->mn', weights, phi, coords[:,2], phi_y))
    #am_y_numerical = -(oe.contract('g,gm,g,gn->mn', weights, phi, coords[:,2], phi_x) - oe.contract('g,gm,g,gn->mn', weights, phi, coords[:,0], phi_z))
    #am_z_numerical = -(oe.contract('g,gm,g,gn->mn', weights, phi, coords[:,0], phi_y) - oe.contract('g,gm,g,gn->mn', weights, phi, coords[:,1], phi_x))
    #am_error_x = am_analytic[0] - am_x_numerical
    #am_error_y = am_analytic[1] - am_y_numerical
    #am_error_z = am_analytic[2] - am_z_numerical
    #print("Analytic AO AM X Error:")
    #print(am_error_x)
    #print("Analytic AO AM Y Error:")
    #print(am_error_y)
    #print("Analytic AO AM Z Error:")
    #print(am_error_z)
    ## Conclusion: Sign is included on anuglar momentum integrals.

    # Nuclear positions (bohr), charges, and masses (electron masses).

    R, _, _, Q, _ = molecule.to_arrays()
    R = np.array(R)
    M = compute_nuclear_masses(molecule)

    #print(Q/np.sum(Q))
    #print(M/np.sum(M))

    # Setting up the phase-space locality and partitioning parameters and partitioning prefactor.
    if parameters.get('ps_bf_partitioning_prefactor', None) == None:
        prefactor = Q.copy()
        print("Using default prefactor selection, i.e. charge.")
    elif parameters.get('ps_bf_partitioning_prefactor', None) == 'charge':
        prefactor = Q.copy()
    elif parameters.get('ps_bf_partitioning_prefactor', None) == 'mass':
        prefactor = M.copy()
    elif parameters.get('ps_bf_partitioning_prefactor', None) == 'equal':
        prefactor = np.ones_like(Q)

    if parameters.get('ps_bf_locality_factor(beta)', None) == None:
        beta = 9.0
        print("Using default locality parameter, i.e. beta = 9.0.")
    else:
        beta = parameters.get('ps_bf_locality_factor(beta)')

    if parameters.get('ps_bf_partitioning_factor(sigma)', None) == None:
        sigma = 2.0
        print("Using default partitioning parameter, i.e. sigma = 2.0.")
    else:
        sigma = parameters.get('ps_bf_partitioning_factor(sigma)')

    # Building the space-partitioning operator, theta.
    coords_diff = coords[:, None, :] - R[None, :, :] # (npts, natom, 3)
    dist_2 = np.sum(coords_diff**2, axis=2) # (npts, natom)
    theta_numerator = prefactor[None, :] * np.exp(-dist_2 / sigma**2 ) # (npts, natom)
    theta_denominator = theta_numerator.sum(axis=1, keepdims=True)  # (npts, natom)
    theta = theta_numerator / theta_denominator # (npts, natom)

    # Numerically integrating the < mu | theta p | nu > integral.
    theta_px = oe.contract('r,rm,ra,rn->amn', weights, phi, theta, phi_x)
    theta_py = oe.contract('r,rm,ra,rn->amn', weights, phi, theta, phi_y)
    theta_pz = oe.contract('r,rm,ra,rn->amn', weights, phi, theta, phi_z)

    # Transposing Gamma' to match Titouan's results. This goes against my understanding of the theory. Awaiting verification.
    for A in range(natom):
        theta_px[A] = theta_px[A].T #
        theta_py[A] = theta_py[A].T #
        theta_pz[A] = theta_pz[A].T #

    # Building the Gamma' integrals.
    G1 = np.zeros((natom,3,nbf,nbf))
    for A in range(natom):
        G1[A][0] -= 0.5 * (theta_px[A] - theta_px[A].T)
        G1[A][1] -= 0.5 * (theta_py[A] - theta_py[A].T)
        G1[A][2] -= 0.5 * (theta_pz[A] - theta_pz[A].T)

    # Building the locality factor, zeta
    zeta = np.zeros((natom,natom))
    for A in range(natom):
        for B in range(natom):
            zeta[A][B] += M[A] * np.exp(-np.linalg.norm(R[A] - R[B])**2 / beta**2)

    # Building J.
    L = np.zeros((natom,3,nbf,nbf))
    J = np.zeros((natom,3,nbf,nbf))
    for A in range(natom):
        L[A][0] += oe.contract('r,rm,r,r,rn->mn', weights, phi, coords_diff[:,A,1], theta[:,A], phi_z)
        L[A][0] -= oe.contract('r,rm,r,r,rn->mn', weights, phi, coords_diff[:,A,2], theta[:,A], phi_y)
        L[A][1] += oe.contract('r,rm,r,r,rn->mn', weights, phi, coords_diff[:,A,2], theta[:,A], phi_x)
        L[A][1] -= oe.contract('r,rm,r,r,rn->mn', weights, phi, coords_diff[:,A,0], theta[:,A], phi_z)
        L[A][2] += oe.contract('r,rm,r,r,rn->mn', weights, phi, coords_diff[:,A,0], theta[:,A], phi_y)
        L[A][2] -= oe.contract('r,rm,r,r,rn->mn', weights, phi, coords_diff[:,A,1], theta[:,A], phi_x)
        # Transposing Gamma'' to match Titouan's results. This goes against my understanding of the theory. Awaiting verification.
        L[A][0] = L[A][0].T #
        L[A][1] = L[A][1].T #
        L[A][2] = L[A][2].T #
        J[A][0] -= 0.5 * (L[A][0] - L[A][0].T)
        J[A][1] -= 0.5 * (L[A][1] - L[A][1].T)
        J[A][2] -= 0.5 * (L[A][2] - L[A][2].T)

    #for A in range(natom):
    #    for alpha in range(3):
    #        print(J[A][alpha])

    # Build the local average position, R^0.
    R_0_numerator = oe.contract('ab,ac->bc', zeta, R)
    R_0_denominator = oe.contract('ab->b', zeta)
    R_0 = np.zeros((natom,3))
    for B in range(natom):
        R_0[B] = R_0_numerator[B] / R_0_denominator[B]

    # TEST: Testing the local average position using eq. 40.
    assert np.allclose(oe.contract('ab,ac->bc', zeta, R) - oe.contract('ab,bc->bc', zeta, R_0), 0, atol=1e-10)

    # Building the moment of inertia like tensor, K.
    K = np.zeros((natom,3,3))
    for B in range(natom):
        X0_TX0 = np.eye(3) * oe.contract('a,a->', R_0[B], R_0[B])
        X0X0_T = oe.contract('a,b->ab', R_0[B], R_0[B])
        for A in range(natom):
            X_TX = np.eye(3) * oe.contract('a,a->', R[A], R[A])
            XX_T = oe.contract('a,b->ab', R[A], R[A])    
            K[B] += zeta[A][B] * ((X_TX - X0_TX0) - (XX_T - X0X0_T))
    #print("K Matrix:")
    #print(K)

    # Compute K^-1 J for Gamma". Using np.linalg.lstsq() to accomadate linear molecules.
    #K_inv_J = oe.contract('abc,acmn->abmn', np.linalg.inv(K), J)
    K_inv_J = np.zeros((natom, 3, nbf, nbf))
    for B in range(natom):
        J_flat = J[B].reshape(3, nbf * nbf)
        x, _, _, _ = np.linalg.lstsq(K[B], J_flat, rcond=None)
        K_inv_J[B] = x.reshape(3, nbf, nbf)

    # Computing Gamma".
    G2 = np.zeros((natom,3,nbf,nbf))
    for A in range(natom):
        for B in range(natom):
            G2[A][0] -= zeta[A][B] * ((R[A][1] - R_0[B][1]) * K_inv_J[B][2] - (R[A][2] - R_0[B][2]) * K_inv_J[B][1])
            G2[A][1] -= zeta[A][B] * ((R[A][2] - R_0[B][2]) * K_inv_J[B][0] - (R[A][0] - R_0[B][0]) * K_inv_J[B][2])
            G2[A][2] -= zeta[A][B] * ((R[A][0] - R_0[B][0]) * K_inv_J[B][1] - (R[A][1] - R_0[B][1]) * K_inv_J[B][0])

    # Compute total Gamma.
    G = G1 + G2
    #print("G1")
    #print(G1)
    #print("G2")
    #print(G2)

    # Building Gamma tilde.
    G_tilde = np.zeros((natom,3,nbf,nbf))

    # Compute the diagonalized overlap matrix, s.
    s, U = np.linalg.eigh(S)

    # Compute Gamma tilde.
    G_tilde_denominator = np.zeros((nbf,nbf))
    for lambd in range(nbf):
        for sigma in range(nbf):
            G_tilde_denominator[lambd][sigma] += (s[lambd] + s[sigma])
    G_tilde = 2.0 * oe.contract('ms,absl,ln->abmn', U, oe.contract('lm,abmn,ns->abls', U.T, G, U) / G_tilde_denominator, U.T)

    # TEST: Testing Gamma tilde's relationship to Gamma with eq. 26.
    for A in range(natom):
        for alpha in range(3):
            GSSG = 0.5 * (G_tilde[A][alpha] @ S + S @ G_tilde[A][alpha])
            assert np.allclose(GSSG - G[A][alpha], 0, atol=1e-12)

    # Compute the second derivative coupling (SDC) integral, zeta tilde.
    zeta_tilde = - oe.contract('abml,ls,absn->abmn', G_tilde, S, G_tilde)

    return PhaseSpaceCoupling(Gamma=G, Gamma_translation=G1, Gamma_rotation=G2, Gamma_tilde=G_tilde,
                              zeta_tilde=zeta_tilde, masses=M)
