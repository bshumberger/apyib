""" Combines all the functions to compute VCD spectra."""

import psi4
import numpy as np
import opt_einsum as oe
import scipy.linalg as la
from apyib.utils import run_psi4
from apyib.perturbations import LEVI_CIVITA
from apyib.utils import compute_F_SO
from apyib.utils import compute_ERI_SO
from apyib.hamiltonian import Hamiltonian
from apyib.hf_wfn import hf_wfn
from apyib.mp2_wfn import mp2_wfn
from apyib.ci_wfn import ci_wfn

GAUGES = ('common-origin', 'distributed-origin')



def compute_distributed_origin_term(geom, APT):
    """Compute the term that refers distributed-origin AATs to the coordinate origin.

    Parameters
    ----------
    geom : ndarray, shape (natom, 3)
        Nuclear positions (bohr): the distributed origins Y_lambda, measured from the coordinate origin.
    APT : ndarray, shape (3 * natom, 3)
        Atomic polar tensor, electronic plus nuclear.

    Returns
    -------
    ndarray, shape (3 * natom, 3)
        (1/4) sum_gamma,delta epsilon[beta, gamma, delta] Y[lambda, gamma] P[lambda alpha, delta].

    Notes
    -----
    Stephens, J. Phys. Chem. 91, 1712 (1987), Eq. 26 with Eq. 31 (origins on the nuclei), in atomic units, for the
    imaginary part the AATs here carry. Added to the distributed-origin AAT it gives the AAT whose rotational strength
    is that of Eq. 31. With the nuclear part Z delta of P it reproduces the common-origin nuclear AAT.
    """
    natom = len(geom)
    term = np.einsum('bgd,lg,lad->lab', LEVI_CIVITA, np.asarray(geom, dtype=float),
                     np.asarray(APT, dtype=float).reshape(natom, 3, 3)) / 4
    return term.reshape(3 * natom, 3)



class vcd(object):
    """
    Combines the functions for the Hessian, APTs, and AATs to compute a VCD spectrum.
    """
    def __init__(self, parameters):
        """Initialise the VCD driver.

        Parameters
        ----------
        parameters : dict
            Calculation parameters.  Required keys: ``'geom'``.
        """
        # Define the calculation parameters.
        self.parameters = parameters

        # Set the molecule.
        self.molecule = psi4.geometry(parameters['geom'])
        self.natom = self.molecule.natom()



    def compute_vcd_from_input(self, Hessian, APT, AAT_electronic, AAT_nuclear, gauge='common-origin'):
        """Compute frequencies, dipole strengths, and rotational strengths from the Hessian, APT, and AAT.

        Parameters
        ----------
        Hessian : ndarray, shape (3 * natom, 3 * natom)
            Nuclear Hessian [E_h / a_0^2].
        APT : ndarray, shape (3 * natom, 3)
            Atomic polar tensor, electronic plus nuclear.
        AAT_electronic, AAT_nuclear : ndarray, shape (3 * natom, 3)
            Electronic and nuclear parts of the AAT, as AnalyticTensor.compute_tensor or
            FiniteDifferenceTensor.compute_tensor return them, in the gauge given.
        gauge : {'common-origin', 'distributed-origin'}, optional
            Gauge the AAT was computed in (default 'common-origin'). For 'distributed-origin' the AAT is referred to
            the coordinate origin with compute_distributed_origin_term and this APT.

        Returns
        -------
        w : ndarray
            Frequencies [cm^-1].
        D : ndarray
            IR intensities [km/mol].
        R : ndarray
            Rotational strengths [esu^2 cm^2 10^44].
        """
        if gauge not in GAUGES:
            raise ValueError(f"Unknown gauge '{gauge}'; choose from {GAUGES}.")
        # Set up physical constants.
        _c = psi4.qcel.constants.get("speed of light in vacuum") # m/s
        _me = psi4.qcel.constants.get("electron mass") # kg
        _na = psi4.qcel.constants.get("Avogadro constant") # 1/mol
        _e = psi4.qcel.constants.get("atomic unit of charge") # C 
        _e0 = psi4.qcel.constants.get("electric constant") # F/m = s^4 A^2/(kg m^3)
        _h = psi4.qcel.constants.get("Planck constant") # J s
        _hbar = _h/(2*np.pi) # J s/rad
        _mu0 = 1/(_c**2 * _e0) # s^2/(m F) = kg m/(s^2 A^2)
        _ke = 1/(4 * np.pi * _e0) # kg m^3/(C^2 s^2)
        _alpha = _ke * _e**2/(_hbar * _c) # dimensionless
        _a0 = _hbar/(_me * _c * _alpha) # m 
        _Eh = (_hbar**2)/(_me * _a0**2) # J 
        _u = 1/(1000 * _na) # kg
        _D = 1/(10**(21) * _c) # C m/Debye
        _bohr2angstroms = _a0 * 10**(10)

        # Frequencies in au --> cm^-1
        conv_freq_au2wavenumber = np.sqrt(_Eh/(_a0 * _a0 * _me)) * (1.0/(2.0 * np.pi * _c * 100.0))
        # IR intensities in au --> km/mol
        conv_ir_au2kmmol = (_e**2 * _ke * _na * np.pi)/(1000 * 3 * _me * _c**2)
        # VCD rotatory strengths in au --> (esu cm)**2 * (10**(44))
        conv_vcd_au2cgs = (_e**2 * _hbar * _a0)/(_me * _c) * (1000 * _c)**2 * (10**(44))

        # Obtain Hessian from user input.
        hessian = Hessian.copy()

        # Mass weight the Cartesian coordinate Hessian [E_h / (m_e * a_0**2].
        mass_weight = np.eye((3 * self.natom))
        for i in range(3 * self.natom):
            mass_weight[i] *= np.sqrt(1 / (self.molecule.mass(i // 3) * _u / _me))

        # Obtain the normal coordinate Hessian [E_h / (m_e * a_0**2].
        hessian_m = mass_weight.T @ hessian @ mass_weight

        # Compute the eigenvalues and eigenvectors.
        l, L_m = np.linalg.eigh(hessian_m)

        # Mass weight the eigenvectors.
        L = mass_weight @ L_m

        # Flip the eigenvalues and eigenvectors and capture only the vibrational degrees of freedom.
        S = np.flip(L, 1)[:,0:(3 * self.natom - 6)]
        l = np.flip(l)[0:(3 * self.natom - 6)]

        # Compute the vibrational frequencies in atomic units.
        w = np.sqrt(l)

        # Compute the APTs in the normal coordinate basis [(e * a_0) / (a_0 * sqrt(m_e))].
        P = APT.copy()
        P_i = P.T @ S
        #print("Length Gauge Atomic Polar Tensor (Normal Mode Basis):")
        #print(P_i.T)

        # Electronic plus nuclear AAT [(e * h) / m_e]; a distributed-origin AAT referred to the coordinate origin.
        M = AAT_electronic + AAT_nuclear
        if gauge == 'distributed-origin':
            geom = np.array(self.molecule.geometry().np)
            M = M + compute_distributed_origin_term(geom, P)

        # Compute the AATs in the normal coordinate basis [(e * h) / m_e].
        M_i = M.T @ S
        #print("Atomic Axial Tensor (Normal Mode Basis):")
        #print(M_i.T)

        # Compute the VCD rotational strengths and IR dipole strengths.
        R = np.zeros((3 * self.natom - 6)) 
        D = np.zeros((3 * self.natom - 6)) 
        for i in range(3 * self.natom - 6):
            R[i] = oe.contract('i,i->', P_i[:,i].real, M_i[:,i].real)
            D[i] = oe.contract('i,i->', P_i[:,i].real, P_i[:,i].real)

        print("\nFrequency   IR Intensity   Rotational Strength")
        print(" (cm-1)      (km/mol)    (esu**2 cm**2 10**44)")
        print("----------------------------------------------")
        for i in range(3 * self.natom - 6): 
            print(f" {w[i] * conv_freq_au2wavenumber:7.2f}     {D[i] * conv_ir_au2kmmol:8.3f}        {R[i] * conv_vcd_au2cgs:8.3f}")

        return w * conv_freq_au2wavenumber, D * conv_ir_au2kmmol, R * conv_vcd_au2cgs



    def compute_LGOI_vcd_from_input(self, Hessian, APT_LG, APT_VG, AAT_electronic, AAT_nuclear):
        """Compute length-gauge, velocity-gauge, and length-gauge origin-invariant (LGOI) VCD quantities.

        Parameters
        ----------
        Hessian : ndarray, shape (3 * natom, 3 * natom)
            Nuclear Hessian [E_h / a_0^2].
        APT_LG, APT_VG : ndarray, shape (3 * natom, 3)
            Length- and velocity-gauge atomic polar tensors, electronic plus nuclear.
        AAT_electronic, AAT_nuclear : ndarray, shape (3 * natom, 3)
            Electronic and nuclear parts of the common-origin AAT.

        Notes
        -----
        Common origin only. The LGOI correction removes the dependence on the common origin; the distributed-origin
        rotational strength has none to remove (Stephens, J. Phys. Chem. 91, 1712 (1987), Eq. 30), so the two are not
        combined.
        """
        # Set up physical constants.
        _c = psi4.qcel.constants.get("speed of light in vacuum") # m/s
        _me = psi4.qcel.constants.get("electron mass") # kg
        _na = psi4.qcel.constants.get("Avogadro constant") # 1/mol
        _e = psi4.qcel.constants.get("atomic unit of charge") # C 
        _e0 = psi4.qcel.constants.get("electric constant") # F/m = s^4 A^2/(kg m^3)
        _h = psi4.qcel.constants.get("Planck constant") # J s
        _hbar = _h/(2*np.pi) # J s/rad
        _mu0 = 1/(_c**2 * _e0) # s^2/(m F) = kg m/(s^2 A^2)
        _ke = 1/(4 * np.pi * _e0) # kg m^3/(C^2 s^2)
        _alpha = _ke * _e**2/(_hbar * _c) # dimensionless
        _a0 = _hbar/(_me * _c * _alpha) # m 
        _Eh = (_hbar**2)/(_me * _a0**2) # J 
        _u = 1/(1000 * _na) # kg
        _D = 1/(10**(21) * _c) # C m/Debye
        _bohr2angstroms = _a0 * 10**(10)

        # Frequencies in au --> cm^-1
        conv_freq_au2wavenumber = np.sqrt(_Eh/(_a0 * _a0 * _me)) * (1.0/(2.0 * np.pi * _c * 100.0))
        # IR intensities in au --> km/mol
        conv_ir_au2kmmol = (_e**2 * _ke * _na * np.pi)/(1000 * 3 * _me * _c**2)
        # VCD rotatory strengths in au --> (esu cm)**2 * (10**(44))
        conv_vcd_au2cgs = (_e**2 * _hbar * _a0)/(_me * _c) * (1000 * _c)**2 * (10**(44))

        # Obtain Hessian from user input.
        hessian = Hessian.copy()

        # Mass weight the Cartesian coordinate Hessian [E_h / (m_e * a_0**2].
        mass_weight = np.eye((3 * self.natom))
        for i in range(3 * self.natom):
            mass_weight[i] *= np.sqrt(1 / (self.molecule.mass(i // 3) * _u / _me))

        # Obtain the normal coordinate Hessian [E_h / (m_e * a_0**2].
        hessian_m = mass_weight.T @ hessian @ mass_weight

        # Compute the eigenvalues and eigenvectors.
        l, L_m = np.linalg.eigh(hessian_m)

        # Mass weight the eigenvectors.
        L = mass_weight @ L_m 

        # Flip the eigenvalues and eigenvectors and capture only the vibrational degrees of freedom.
        S = np.flip(L, 1)[:,0:(3 * self.natom - 6)] 
        l = np.flip(l)[0:(3 * self.natom - 6)] 

        # Compute the vibrational frequencies in atomic units.
        w = np.sqrt(l)

        # Compute the length gauge APTs in the normal coordinate basis [(e * a_0) / (a_0 * sqrt(m_e))].
        P_r = APT_LG.copy()
        P_ri = P_r.T @ S 
        #print("Length Gauge Atomic Polar Tensor (Normal Mode Basis):")
        #print(P_ri.T)

        # Compute velocity gauge APTs.
        P_p = APT_VG.copy()
        P_pi = P_p.T @ S 
        #print("Velocity Gauge Atomic Polar Tensor (Normal Mode Basis):")
        #print(P_pi.T)

        # Electronic plus nuclear AAT [(e * h) / m_e].
        M = AAT_electronic + AAT_nuclear

        # Compute the AATs in the normal coordinate basis [(e * h) / m_e].
        print("Total AAT (Cartesian Coordinate Basis):")
        print(M)
        M_i = M.T @ S 
        #print("Atomic Axial Tensor (Normal Mode Basis):")
        #print(M_i.T)

        # Compute tensor to SVD.
        R_rl_list = []
        R_pl_list = []
        R_rl_LGOI_list = []
        D_rr_list = []
        D_rp_list = []
        D_pp_list = []
        DoS_list = []
        det_U = []
        det_V = []

        for i in range(3 * self.natom - 6):
            R_rl = np.zeros((3, 3))
            R_pl = np.zeros((3, 3))
            D_rr = np.zeros((3, 3))
            D_rp = np.zeros((3, 3))
            D_pp = np.zeros((3, 3))
 
            # Compute the full rotatory strength and dipole strength tensor for a given normal mode i.
            for a in range(3):
                for b in range(3):
                    R_rl[a][b] = P_ri[a,i].real * M_i[b,i].real
                    R_pl[a][b] = P_pi[a,i].real * M_i[b,i].real
                    D_rr[a][b] = P_ri[a,i].real * P_ri[b,i].real
                    D_rp[a][b] = P_ri[a,i].real * P_pi[b,i].real
                    D_pp[a][b] = P_pi[a,i].real * P_pi[b,i].real

            # Compute the trace of the length gauge and velocity gauge rotatory strengths and length gauge, velocity gauge, and mixed gauge dipole strengths.
            R_rl_list.append(np.trace(R_rl))
            R_pl_list.append(np.trace(R_pl))
            D_rr_list.append(np.trace(D_rr))
            D_rp_list.append(np.trace(D_rp))
            D_pp_list.append(np.trace(D_pp))

            # Compute LGOI rotatory strength.
            U, D_rp_diag, Vt = np.linalg.svd(D_rp)
            det_U.append(np.linalg.det(U))
            det_V.append(np.linalg.det(Vt))

            R_rl_LGOI = U.T @ R_rl @ Vt.T
            R_rl_LGOI_list.append(np.trace(R_rl_LGOI))

            # Compute degree of symmetry.
            A_rp = 0.5 * (D_rp - D_rp.T)
            norm_A_rp = np.linalg.norm(A_rp, ord='fro')
            norm_D_rp = np.linalg.norm(D_rp, ord='fro')
            DoS = 1 - (norm_A_rp / norm_D_rp)
            DoS_list.append(DoS)

        print("\nMode   Frequency              IR Intensity                       Rotational Strength                Analysis")
        print("        (cm-1)                  (km/mol)                        (esu**2 cm**2 10**44)")
        print("                      LG          VG          Mixed           LG          VG          LG(OI)      DoS   det(U)  det(V)")
        print("----------------------------------------------------------------------------------------------------------------------------")
        for i in range(3 * self.natom - 6): 
            print(f"{3 * self.natom - 6 - i}      {w[i] * conv_freq_au2wavenumber:7.2f}    {D_rr_list[i] * conv_ir_au2kmmol:8.3f}     {D_pp_list[i] * conv_ir_au2kmmol:8.3f}     {D_rp_list[i] * conv_ir_au2kmmol:8.3f}     {R_rl_list[i] * conv_vcd_au2cgs:8.3f}     {R_pl_list[i] * conv_vcd_au2cgs:8.3f}     {R_rl_LGOI_list[i] * conv_vcd_au2cgs:8.3f}   {DoS_list[i]:8.3f} {det_U[i]:8.3f} {det_V[i]:8.3f}")

        D_rr_list = np.array(D_rr_list)
        D_pp_list = np.array(D_pp_list)
        R_rl_list = np.array(R_rl_list)
        R_pl_list = np.array(R_pl_list)
        R_rl_LGOI_list = np.array(R_rl_LGOI_list)

        return w * conv_freq_au2wavenumber, D_rr_list * conv_ir_au2kmmol, D_pp_list * conv_ir_au2kmmol, R_rl_list * conv_vcd_au2cgs, R_pl_list * conv_vcd_au2cgs, R_rl_LGOI_list * conv_vcd_au2cgs









