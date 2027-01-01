"""This script contains a set of functions for comparisons, improved performance, and regular operations associated with multiple methods."""

import numpy as np
import psi4
import opt_einsum as oe
from apyib.perturbations import get_field



class ConvergenceError(RuntimeError):
    """Raised when an iterative solver reaches max_iterations without meeting its convergence criteria.

    Attributes
    ----------
    solver : str
        The solver that stopped, e.g. 'SCF' or 'CISD (SO)'.
    iterations : int
        The number of iterations taken.
    changes : dict of str to float
        The size of the last change in each tested quantity: 'E' (energy), 'D' (density), 't1', 't2' (amplitudes).
    thresholds : dict of str to float
        The threshold for each tested quantity.
    """

    def __init__(self, solver, iterations, changes, thresholds):
        self.solver, self.iterations, self.changes, self.thresholds = solver, iterations, changes, thresholds
        report = ', '.join(f"|delta {name}| = {changes[name]:.2e} (threshold {thresholds[name]:.0e}"
                           f"{'' if changes[name] < thresholds[name] else ', not met'})" for name in changes)
        super().__init__(f"{solver} did not converge in {iterations} iterations: {report}.")


def get_correlated_convergence(parameters):
    """Return the convergence thresholds of the correlated amplitude solvers.

    Parameters
    ----------
    parameters : dict
        Calculation parameters.

    Returns
    -------
    e_convergence : float
        Threshold on the change in the correlated energy (or its derivative) between iterations:
        parameters['e_convergence_correlated'], or parameters['e_convergence'] when it is not given.
    t_convergence : float
        Threshold on the norm of the change in each amplitude block between iterations, sqrt(sum |t_old - t|^2):
        parameters['t_convergence'], or parameters['d_convergence'] when it is not given.

    Notes
    -----
    The SCF keeps e_convergence and d_convergence; these two let the CI and CC amplitudes (and their derivatives) be
    converged separately. Left out, they reproduce the SCF thresholds, as every solver used before they existed.
    """
    e_convergence = parameters.get('e_convergence_correlated')
    t_convergence = parameters.get('t_convergence')
    return (parameters['e_convergence'] if e_convergence is None else e_convergence,
            parameters['d_convergence'] if t_convergence is None else t_convergence)


def run_psi4(parameters, method='RHF'):
    """ 
    Run Psi4 for comparison to the apyib code. Note that psi4 does not do magnetic field perturbations.
    """
    # Set Psi4 options..
    psi4.core.clean_options()
    psi4.set_output_file("output.dat", False)
    psi4.set_memory('2 GB')

    # Input geometry for Psi4.
    molecule = psi4.geometry(parameters['geom'])
    molecule.fix_orientation(True)
    molecule.fix_com(True)
    molecule.update_geometry()

    # Psi4 takes the electric field with the opposite sign; zero when no field is given.
    F_el = list(-get_field(parameters, 'F_el'))

    # Set the basis set, convergence criteria, and perturbation for the calculation.
    psi4.set_options({'basis': parameters['basis'],
                    'scf_type':'pk',
                    'e_convergence': parameters['e_convergence'],
                    'd_convergence': parameters['d_convergence'],
                    'DIIS': parameters['DIIS'],
                    'freeze_core': parameters['freeze_core'],
                    'mp2_type': 'conv',
                    'PERTURB_H': True,
                    'PERTURB_WITH':'DIPOLE',
                    'PERTURB_DIPOLE': F_el})

    if method == 'RHF':
        # Run Psi4 Hartree-Fock code and return the energy and wavefunction.
        e, wfn = psi4.energy("scf", return_wfn=True)

    elif method == 'MP2':
        # Run Psi4 MP2 code and return the energy and wavefunction.
        e, wfn = psi4.energy("mp2", return_wfn=True)

    elif method == 'CISD':
        # Run Psi4 CISD code and return the energy and wavefunction.
        e, wfn = psi4.energy("cisd", return_wfn=True)

    elif method == 'CCSD':
        # Run Psi4 CCSD code and return the energy and wavefunction.
        psi4.set_options({'cc_type': 'conv'})
        e, wfn = psi4.energy("ccsd", return_wfn=True)

    else:
        raise ValueError(
            f"run_psi4 does not know how to run method '{method}'. "
            f"Supported: 'RHF', 'MP2', 'CISD', 'CCSD'."
        )

    return e, wfn



def solve_general_DIIS(parameters, res_vec, t_vec, e_iter, t_iter, iteration, min_DIIS=1, max_DIIS=7):
    """ 
    Solve the direct inversion of the iterative subspace (DIIS) equations for improved CI convergence.
    """
    # Truncate the storage of the error matrices for stability reasons.
    if len(e_iter[0]) > max_DIIS:
        while len(e_iter[0]) > max_DIIS:
            e_iter = np.delete(e_iter, 0, axis=1)
            t_iter = np.delete(t_iter, 0, axis=1)
    
    # Compute the error matrix.
    e_diis = res_vec.copy()

    if iteration != 1:
        e_iter = np.hstack((e_iter, np.atleast_2d(e_diis).T))
        t_iter = np.hstack((t_iter, np.atleast_2d(t_vec).T))

    B = oe.contract('om,on->mn', np.conjugate(e_iter), e_iter)
    row = np.zeros((len(B)))
    col = np.zeros((len(B)+1))
    B = np.vstack((B, row))
    B = np.hstack((B, np.atleast_2d(col).T))
    B[-1,:] = -1
    B[:,-1] = -1
    B[-1,-1] = 0

    # Build the "A" matrix for the system of linear equations.
    A = np.zeros(len(B))
    A[-1] = -1

    # Solve the system of linear equations.
    C_diis = np.linalg.solve(B,A)
    
    # Solve for new flattened t-amplitudes matrix.
    t_vec = oe.contract('j,ij->i', C_diis[0:-1], t_iter)

    return t_vec, e_iter, t_iter



def get_slices(parameters, wfn):
    """Return orbital index slices for MO coefficient and integral arrays.

    Parameters
    ----------
    parameters : dict
        Calculation parameters; ``'method'`` and ``'freeze_core'`` are used.
    wfn : hf_wfn
        Converged RHF wavefunction.

    Returns
    -------
    C_list : list of slice
        ``[frozen-core, occupied, virtual, total-active]`` slices into the
        full MO coefficient matrix (size ``nbf``).
    I_list : list of slice
        ``[frozen-core, occupied, virtual, total-active]`` slices into the
        MO/SO integral arrays (size ``nbf - nfzc`` for spatial, ``2*(nbf -
        nfzc)`` for spin-orbital methods).
    """
    # Define the number of occupied and virtual orbitals.
    nfzc = wfn.H.basis_set.n_frozen_core()
    nbf = wfn.nbf
    no = wfn.ndocc
    nv = wfn.nbf - wfn.ndocc

    # Define the slices for molecular orbital coefficients (to be used in computing of F_MO and ERI_MO).
    f = slice(0, nfzc)
    o = slice(nfzc, no)
    v = slice(no, nbf)
    t = slice(nfzc, nbf)

    C_list = [f, o, v, t]

    # Define the slices for the molecular orbital basis integrals (to be used in computing E and the t-amplitudes).
    if parameters['method'] == 'RHF' or parameters['method'] == 'MP2' or parameters['method'] == 'CID' or parameters['method'] == 'CISD':
        f_ = slice(0, nfzc)
        o_ = slice(0, no - nfzc)
        v_ = slice(no - nfzc, nbf - nfzc)
        t_ = slice(0, nbf - nfzc)
    elif parameters['method'] == 'MP2_SO' or parameters['method'] == 'CID_SO' or parameters['method'] == 'CISD_SO' or parameters['method'] == 'CCSD_SO':
        f_ = slice(0, 2*nfzc)
        o_ = slice(0, 2*no - 2*nfzc)
        v_ = slice(2*no - 2*nfzc, 2*nbf - 2*nfzc)
        t_ = slice(0, 2*nbf - 2*nfzc)

    I_list = [f_, o_, v_, t_]

    return C_list, I_list



def compute_F_MO(parameters, wfn, C_list): 
    """ 
    Computes the MO basis Fock matrix from the AO basis.
    """
    # Set up the slices for frozen core, total, occupied, and virtual orbital subspaces.
    f = C_list[0]
    o = C_list[1]
    v = C_list[2]
    t = C_list[3]

    # Get wavefunction coefficients.
    C = wfn.C

    # Set up the one-electron AO integrals.
    h_AO = wfn.H.T + wfn.H.V

    # Set up the two-electron AO integrals.
    ERI_AO = wfn.H.ERI.copy()

    # Compute frozen core energy and append frozen core operator.
    E_fc = 0
    if parameters['freeze_core'] == True:
        C_fc = C[:,f]
        D_fc = oe.contract('mp,np->mn', C_fc, np.conjugate(C_fc))
        h_AO_fc = h_AO + oe.contract('ls,mnls->mn', D_fc, 2 * ERI_AO - ERI_AO.swapaxes(1,2))
        E_fc = oe.contract('nm,mn->', D_fc, h_AO + h_AO_fc)
        h_AO = h_AO_fc

    # Compute the density.
    D = oe.contract('mp,np->mn', C[:,o], np.conjugate(C[:,o]))

    # Compute the Fock matrix elements.
    F_AO = h_AO + oe.contract('ls,mnls->mn', D, 2 * ERI_AO - ERI_AO.swapaxes(1,2))

    # Compute MO Fock matrix elements.
    F_MO = oe.contract('ip,ij,jq->pq', np.conjugate(C[:,t]), F_AO, C[:,t])

    return F_MO, E_fc



def compute_ERI_MO(ERI_AO, C):
    """
    Computes the MO basis electron repulsion integrals <pq|rs> from the AO basis.

    Parameters
    ----------
    ERI_AO : numpy.ndarray
        AO basis integrals (mu nu|lambda sigma), as Psi4 gives them.
    C : numpy.ndarray
        Orbital coefficients, one column per orbital: all orbitals, or the active ones.

    Returns
    -------
    ERI_MO : numpy.ndarray
        ERI_MO[p,q,r,s] = <pq|rs> = int phi_p^*(1) phi_q^*(2) r_12^-1 phi_r(1) phi_s(2).

    Notes
    -----
    <pq|rs> = (pr|qs) = sum C_mu,p^* C_lambda,r (mu lambda|nu sigma) C_nu,q^* C_sigma,s, built one orbital at a time
    so each step is O(N^5) rather than a single O(N^8) contraction.
    """
    # (pq|rs), one index at a time.
    ERI_MO = oe.contract('mnlg,gs->mnls', ERI_AO, C)
    ERI_MO = oe.contract('mnls,lr->mnrs', ERI_MO, np.conjugate(C))
    ERI_MO = oe.contract('nq,mnrs->mqrs', C, ERI_MO)
    ERI_MO = oe.contract('mp,mqrs->pqrs', np.conjugate(C), ERI_MO)

    return ERI_MO.swapaxes(1, 2)  # (pr|qs) -> <pq|rs>



def compute_F_SO(F_MO):
    """
    Compute the spin orbital basis Fock matrix from the MO basis Fock matrix.
    """
    # Compute number of spin orbitals.
    nSO = 2*F_MO.shape[0]

    # Compute the SO Fock matrix.
    cast_type = F_MO.dtype
    F_SO = np.zeros([nSO, nSO], dtype=cast_type)
    #F_SO = F_SO.astype('complex128')
    for p in range(0, nSO):
        if p % 2 == 0:
            p_spin = 1
        elif p % 2 != 0:
            p_spin = -1
        for q in range(0, nSO):
            if q % 2 == 0:
                q_spin = 1
            elif q % 2 != 0:
                q_spin = -1

            # Compute the spin integration.
            spin_int = p_spin * q_spin
            if spin_int < 0:
                spin_int = 0

            # Compute spin orbital matrix elements.
            F_SO[p,q] = F_MO[p//2,q//2] * spin_int

    return F_SO



def compute_ERI_SO(ERI_MO):
    """
    Compute the spin orbital electron repulsion integrals <pq|rs> from the MO basis integrals <pq|rs>.

    Notes
    -----
    Spin orbital p is spatial orbital p//2 with spin alpha (p even) or beta (p odd). Electron 1 carries p and r,
    electron 2 carries q and s, so <pq|rs>_SO = <pq|rs>_MO when p and r share a spin and q and s share a spin, and
    zero otherwise.
    """
    # Compute the number of spin orbitals.
    #nSO = 2 * wfn.nbf
    nSO0 = 2*ERI_MO.shape[0]
    nSO1 = 2*ERI_MO.shape[1]
    nSO2 = 2*ERI_MO.shape[2]
    nSO3 = 2*ERI_MO.shape[3]

    # Compute the SO ERIs.
    cast_type = ERI_MO.dtype
    ERI_SO = np.zeros([nSO0, nSO1, nSO2, nSO3], dtype=cast_type)
    #ERI_SO = ERI_SO.astype('complex128')
    for p in range(0, nSO0):
        if p % 2 == 0:
            p_spin = 1
        elif p % 2 != 0:
            p_spin = -1
        for q in range(0, nSO1):
            if q % 2 == 0:
                q_spin = 1
            elif q % 2 != 0:
                q_spin = -1
            for r in range(0, nSO2):
                if r % 2 == 0:
                    r_spin = 1
                elif r % 2 != 0:
                    r_spin = -1
                for s in range(0, nSO3):
                    if s % 2 == 0:
                        s_spin = 1
                    elif s % 2 != 0:
                        s_spin = -1

                    # Compute the spin integration.
                    spin_int_pr = p_spin * r_spin  # electron 1
                    if spin_int_pr < 0:
                        spin_int_pr = 0
                    spin_int_qs = q_spin * s_spin  # electron 2
                    if spin_int_qs < 0:
                        spin_int_qs = 0
                    spin_int = spin_int_pr * spin_int_qs

                    # Compute spin orbital matrix elements.
                    ERI_SO[p,q,r,s] = ERI_MO[p//2,q//2,r//2,s//2] * spin_int

    return ERI_SO



# Computes the molecular orbital overlap between two wavefunctions.
def compute_mo_overlap(ndocc, nbf, bra_basis, bra_wfn, ket_basis, ket_wfn):
    """Compute the MO overlap matrix between two wavefunctions.

    Parameters
    ----------
    ndocc : int
        Number of doubly occupied orbitals.
    nbf : int
        Number of basis functions.
    bra_basis, ket_basis : psi4.core.BasisSet
        Basis sets for the bra and ket wavefunctions (may differ for
        displaced geometries).
    bra_wfn, ket_wfn : ndarray, shape (nbf, nbf)
        MO coefficient matrices.

    Returns
    -------
    mo_overlap : ndarray, shape (nbf, nbf)
        MO overlap matrix ``<bra|ket>``.
    """
    mints = psi4.core.MintsHelper(bra_basis)

    if bra_basis == ket_basis:
        ao_overlap = mints.ao_overlap().np
    elif bra_basis != ket_basis:
        ao_overlap = mints.ao_overlap(bra_basis, ket_basis).np

    #mo_overlap = np.zeros_like(ao_overlap)
    #mo_overlap = mo_overlap.astype('complex128')

    mo_overlap = oe.contract('mp,mn,nq->pq', np.conjugate(bra_wfn), ao_overlap, ket_wfn)

    #for m in range(0, nbf):
    #    for n in range(0, nbf):
    #        for mu in range(0, nbf):
    #            for nu in range(0, nbf):
    #                mo_overlap[m, n] += np.conjugate(np.transpose(bra_wfn[mu, m])) *  ao_overlap[mu, nu] * ket_wfn[nu, n]
    return mo_overlap



# Computes the spin orbital overlap from the molecular orbital overlap.
def compute_so_overlap(nbf, mo_overlap):
    """  
    Compute the spin orbital basis overlap matrix from the MO basis overlap matrix.
    """
    # Compute number of spin orbitals.
    nSO = 2 * nbf

    # Compute the SO Fock matrix.
    cast_type = mo_overlap.dtype
    S_SO = np.zeros([nSO, nSO], dtype=cast_type)
    for p in range(0, nSO):
        if p % 2 == 0:
            p_spin = 1  
        elif p % 2 != 0:
            p_spin = -1 
        for q in range(0, nSO):
            if q % 2 == 0:
                q_spin = 1  
            elif q % 2 != 0:
                q_spin = -1 

            # Compute the spin integration.
            spin_int = p_spin * q_spin
            if spin_int < 0: 
                spin_int = 0  

            # Compute spin orbital matrix elements.
            S_SO[p,q] = mo_overlap[p//2,q//2] * spin_int

    return S_SO



# Compute MO-level phase correction.
def compute_phase(ndocc, nbf, unperturbed_basis, unperturbed_wfn, ket_basis, ket_wfn):
    """Phase-correct ket MO coefficients relative to an unperturbed reference.

    Aligns the sign of each MO in ``ket_wfn`` to match the reference by
    dividing out the complex phase factor from the MO overlap diagonal.

    Parameters
    ----------
    ndocc : int
        Number of doubly occupied orbitals.
    nbf : int
        Number of basis functions.
    unperturbed_basis : psi4.core.BasisSet
        Basis set of the reference (unperturbed) geometry.
    unperturbed_wfn : ndarray, shape (nbf, nbf)
        MO coefficients of the reference geometry.
    ket_basis : psi4.core.BasisSet
        Basis set of the displaced geometry.
    ket_wfn : ndarray, shape (nbf, nbf)
        MO coefficients to be phase-corrected.

    Returns
    -------
    new_ket_wfn : ndarray, shape (nbf, nbf)
        Phase-corrected MO coefficients.
    """
    # Compute MO overlaps.
    mo_overlap1 = compute_mo_overlap(ndocc, nbf, unperturbed_basis, unperturbed_wfn, ket_basis, ket_wfn)
    mo_overlap2 = np.conjugate(np.transpose(mo_overlap1))

    new_ket_wfn = np.zeros_like(ket_wfn)

    # Compute the phase corrected coefficients.
    for m in range(0, nbf):
        # Compute the normalization.
        N = np.sqrt(mo_overlap1[m][m] * mo_overlap2[m][m])

        # Compute phase factor.
        phase_factor = mo_overlap1[m][m] / N

        # Compute phase corrected overlap.
        for mu in range(0, nbf):
            new_ket_wfn[mu][m] = ket_wfn[mu][m] * (phase_factor ** -1)

    return new_ket_wfn



def total_energy(E_list):
    """Return the sum of all energy components in an energy list.

    Parameters
    ----------
    E_list : list
        Energy list returned by :func:`apyib.energy.energy`. For standard
        calculations this is ``[E_SCF, E_corr, E_nuc]``; for phase-space
        calculations a fourth element ``T_nuc`` is appended.

    Returns
    -------
    float or complex
        Sum of all energy components in ``E_list``.
    """
    return sum(E_list)


def line_shape(frequency, intensity, fwhm, number_of_points, min_freq, max_freq):
    """Broaden discrete VCD/IR intensities into a Lorentzian line-shape spectrum.

    Standalone helper for plotting spectra from computed peak frequencies and
    intensities (e.g. in external analysis scripts or notebooks). It is not
    called elsewhere in the package.

    Parameters
    ----------
    frequency : array_like
        Peak positions (cm^-1).
    intensity : array_like
        Peak intensities, aligned with ``frequency`` (rotatory strengths are
        expected in the 10^44 cgs convention used for reporting).
    fwhm : float
        Full width at half maximum of the Lorentzian (cm^-1).
    number_of_points : int
        Number of points sampled across the frequency axis.
    min_freq, max_freq : float
        Lower and upper bounds of the frequency axis (cm^-1).

    Returns
    -------
    freq_axis : ndarray
        Sampled frequency grid (cm^-1).
    ints_axis : ndarray
        Broadened intensity at each grid point.
    """
    # Set up physical constants.
    _c = psi4.qcel.constants.get("speed of light in vacuum") # m/s
    _na = psi4.qcel.constants.get("Avogadro constant") # 1/mol
    _h = psi4.qcel.constants.get("Planck constant") # J s

    # Convert to cgs units.
    _c = _c * 10**2 # cm / s
    _h = _h * 10**7 # g cm^2 / s

    # Sorts the frequencies and intensities for a given test in ascending order of frequencies.
    freq, ints = zip(*sorted(zip(frequency, intensity)))

    # Multiplying by rotatory strengths by 10^44 to since it was pulled out previously for reporting when converting to cgs units.
    ints = np.array(ints)
    ints *= (1 / 10**(44))

    # Define the interval at which points will be plotted for the x-coordinate.
    delta = float((max_freq - min_freq)/number_of_points)

    # Obtain the values associated with the x-coordinates in cm-1.
    freq_axis = np.arange(min_freq, max_freq, delta)

    # Initialize the array associated with the y-coordinates.
    ints_axis = np.zeros_like(freq_axis)

    # Compute the intensity associated with the given frequency.
    for a in range(len(freq_axis)):
        for b in range(len(freq)):
            #ints_axis[a] += ints[b]*((0.5 * fwhm)**2/(4*(freq_axis[a]-freq[b])**2+(0.5 * fwhm)**2))
            ints_axis[a] += 10**3 * (32*np.pi**3*_na*freq_axis[a])/(3000*_h*_c*np.log(10)) * ints[b]*(((0.5*fwhm)/np.pi)/((freq[b]-freq_axis[a])**2+(0.5 * fwhm)**2))

    return freq_axis, ints_axis



def lu_factorization(A):
    """Custom LU factorization which avoids any row or column swapping.

    Parameters
    ----------
    A : ndarray, shape (nbf, nbf)
        nonorthogonal overlap matrix ``<bra|ket>``.

    Returns
    -------
    L : ndarray, shape (nbf, nbf)
        lower triangle from LU decomposition
    U : ndarray, shape (nbf, nbf)
        upper triangle from LU decomposition
    """
    # Set up number of orbitals and upper- and lower-triangular matrices.
    # Both factors take the number type of the overlap matrix, promoted to at least floating point, so a complex
    # overlap (magnetic field on) keeps its imaginary part and an integer input is not rounded off.
    t = len(A)
    number_type = np.result_type(A, float)
    L = np.eye(t, dtype=number_type)
    U = np.array(A, dtype=number_type)

    for C in range(0,t):
        for R in range(C+1,t):
            L[R,C] += U[R,C] / U[C,C]
            U[R,:] = U[R,:] - L[R,C] * U[C,:]

    return L, U










