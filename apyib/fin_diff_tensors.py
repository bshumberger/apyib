"""Contains the finite-difference atomic tensors built from nuclear displacements paired with a field (AATs, VG APTs)."""

import gc
import time
import numpy as np
import opt_einsum as oe
from apyib.utils import compute_mo_overlap
from apyib.utils import compute_so_overlap
from apyib.utils import lu_factorization
from apyib.hamiltonian import Hamiltonian
from apyib.perturbations import compute_magnetic_gauge_origin



class FiniteDifferenceTensor(object):
    """An atomic tensor computed by finite difference from nuclear displacements paired with a field.

    Attributes
    ----------
    perturbation : FieldPerturbation
        The field paired with the nuclear displacements; it fixes the overlap prefactor and the nuclear term.
    finite_difference_factor : float
        overlap_prefactor / (4 h_R h_F), multiplying the imaginary part of the four-point overlap sum.
    geom : ndarray, shape (natom, 3)
        Reference nuclear positions (bohr), for the nuclear term.
    Z : ndarray, shape (natom,)
        Nuclear charges, for the nuclear term.

    Notes
    -----
    The electronic part of element (lambda alpha, beta) is overlap_prefactor times the imaginary part of
    < dPsi/dR_lambda alpha | dPsi/dF_beta >, each derivative taken by central difference. The AAT (magnetic field) and
    the VG APT (vector potential) differ only in the prefactor and the nuclear term.
    """
    def __init__(self, parameters, perturbation, wfn, unperturbed_C, unperturbed_basis, unperturbed_T, displaced):
        """Store the displaced wavefunctions and their MO overlaps.

        Parameters
        ----------
        parameters : dict
            Calculation parameters.
        perturbation : FieldPerturbation
            The field paired with the nuclear displacements (perturbations.MAGNETIC_FIELD or
            perturbations.VECTOR_POTENTIAL).
        wfn : hf_wfn
            Reference (unperturbed) RHF wavefunction.
        unperturbed_C : ndarray
            MO coefficients at the reference geometry.
        unperturbed_basis : psi4.core.BasisSet
            Basis set at the reference geometry.
        unperturbed_T : list
            Amplitude list at the reference geometry.
        displaced : DisplacedWavefunctions
            Wavefunctions at the +/- nuclear displacements and +/- field perturbations, from
            fin_diff.finite_difference.compute_displaced_wavefunctions or the parallel driver.
        """
        self.perturbation = perturbation

        # Wavefunctions at the nuclear displacements.
        self.nuc_pos_C = displaced.nuc_pos_C
        self.nuc_neg_C = displaced.nuc_neg_C
        self.nuc_pos_T = displaced.nuc_pos_T
        self.nuc_neg_T = displaced.nuc_neg_T
        nuc_pos_basis = displaced.nuc_pos_basis
        nuc_neg_basis = displaced.nuc_neg_basis

        # Wavefunctions at the field perturbations.
        self.field_pos_C = displaced.field_pos_C
        self.field_neg_C = displaced.field_neg_C
        self.field_pos_T = displaced.field_pos_T
        self.field_neg_T = displaced.field_neg_T
        field_pos_basis = displaced.field_pos_basis
        field_neg_basis = displaced.field_neg_basis

        # Step sizes.
        self.nuc_pert_strength = displaced.nuc_pert_strength
        self.field_pert_strength = displaced.field_pert_strength
        self.finite_difference_factor = perturbation.overlap_prefactor / (4 * self.nuc_pert_strength * self.field_pert_strength)

        # Unperturbed wavefunction.
        self.unperturbed_C = unperturbed_C
        self.unperturbed_T = unperturbed_T

        # Orbital spaces and the nuclei, for the nuclear term.
        H = Hamiltonian(parameters)
        natom = H.molecule.natom()
        geom, _, _, Z, _ = H.molecule.to_arrays()
        self.geom = geom
        self.Z = Z
        self.gauge_origin = compute_magnetic_gauge_origin(parameters)
        self.nbf = wfn.nbf
        self.ndocc = wfn.ndocc
        self.nfzc = wfn.H.basis_set.n_frozen_core()
        self.parameters = parameters

        # Compute MO overlaps. RHF needs them too, for the LU routes.
        # < psi | psi >
        mo_overlap_uu = compute_mo_overlap(self.ndocc, self.nbf, unperturbed_basis, self.unperturbed_C, unperturbed_basis, self.unperturbed_C)
        if parameters['method'] == 'MP2_SO' or parameters['method'] == 'CID_SO' or parameters['method'] == 'CISD_SO':
            so_overlap_uu = compute_so_overlap(self.nbf, mo_overlap_uu)
            self.overlap_uu = so_overlap_uu
        else:
            self.overlap_uu = mo_overlap_uu

        # < psi | dpsi/dF >
        self.overlap_up = []
        self.overlap_un = []
        for beta in range(3):
            mo_overlap_up = compute_mo_overlap(self.ndocc, self.nbf, unperturbed_basis, self.unperturbed_C, field_pos_basis[beta], self.field_pos_C[beta])
            mo_overlap_un = compute_mo_overlap(self.ndocc, self.nbf, unperturbed_basis, self.unperturbed_C, field_neg_basis[beta], self.field_neg_C[beta])
            if parameters['method'] == 'MP2_SO' or parameters['method'] == 'CID_SO' or parameters['method'] == 'CISD_SO':
                so_overlap_up = compute_so_overlap(self.nbf, mo_overlap_up)
                so_overlap_un = compute_so_overlap(self.nbf, mo_overlap_un)
                self.overlap_up.append(so_overlap_up)
                self.overlap_un.append(so_overlap_un)
            else:
                self.overlap_up.append(mo_overlap_up)
                self.overlap_un.append(mo_overlap_un)

        # < dpsi/dR | psi >
        self.overlap_pu = []
        self.overlap_nu = []
        for alpha in range(3*natom):
            mo_overlap_pu = compute_mo_overlap(self.ndocc, self.nbf, nuc_pos_basis[alpha], self.nuc_pos_C[alpha], unperturbed_basis, self.unperturbed_C)
            mo_overlap_nu = compute_mo_overlap(self.ndocc, self.nbf, nuc_neg_basis[alpha], self.nuc_neg_C[alpha], unperturbed_basis, self.unperturbed_C)
            if parameters['method'] == 'MP2_SO' or parameters['method'] == 'CID_SO' or parameters['method'] == 'CISD_SO':
                so_overlap_pu = compute_so_overlap(self.nbf, mo_overlap_pu)
                so_overlap_nu = compute_so_overlap(self.nbf, mo_overlap_nu)
                self.overlap_pu.append(so_overlap_pu)
                self.overlap_nu.append(so_overlap_nu)
            else:
                self.overlap_pu.append(mo_overlap_pu)
                self.overlap_nu.append(mo_overlap_nu)

        # < dpsi/dR | dpsi/dF >
        alpha = 3 * natom
        beta = 3
        self.overlap_pp = [[[] for _ in range(beta)] for _ in range(alpha)]
        self.overlap_pn = [[[] for _ in range(beta)] for _ in range(alpha)] 
        self.overlap_np = [[[] for _ in range(beta)] for _ in range(alpha)] 
        self.overlap_nn = [[[] for _ in range(beta)] for _ in range(alpha)] 
        for alpha in range(3*natom):
            for beta in range(3):
                mo_overlap_pp = compute_mo_overlap(self.ndocc, self.nbf, nuc_pos_basis[alpha], self.nuc_pos_C[alpha], field_pos_basis[beta], self.field_pos_C[beta])
                mo_overlap_pn = compute_mo_overlap(self.ndocc, self.nbf, nuc_pos_basis[alpha], self.nuc_pos_C[alpha], field_neg_basis[beta], self.field_neg_C[beta])
                mo_overlap_np = compute_mo_overlap(self.ndocc, self.nbf, nuc_neg_basis[alpha], self.nuc_neg_C[alpha], field_pos_basis[beta], self.field_pos_C[beta])
                mo_overlap_nn = compute_mo_overlap(self.ndocc, self.nbf, nuc_neg_basis[alpha], self.nuc_neg_C[alpha], field_neg_basis[beta], self.field_neg_C[beta])
                if parameters['method'] == 'MP2_SO' or parameters['method'] == 'CID_SO' or parameters['method'] == 'CISD_SO':
                    self.overlap_pp[alpha][beta] = compute_so_overlap(self.nbf, mo_overlap_pp)
                    self.overlap_pn[alpha][beta] = compute_so_overlap(self.nbf, mo_overlap_pn)
                    self.overlap_np[alpha][beta] = compute_so_overlap(self.nbf, mo_overlap_np)
                    self.overlap_nn[alpha][beta] = compute_so_overlap(self.nbf, mo_overlap_nn)
                else:
                    self.overlap_pp[alpha][beta] = mo_overlap_pp
                    self.overlap_pn[alpha][beta] = mo_overlap_pn
                    self.overlap_np[alpha][beta] = mo_overlap_np
                    self.overlap_nn[alpha][beta] = mo_overlap_nn



    # Computes the determinant of the occupied space for some general row and column swap.
    def compute_SO_det(self, overlap, bra_indices, ket_indices):
        """Compute the occupied-block determinant after swapping bra/ket rows and columns."""
        nocc = 2 * self.ndocc
        S = overlap.copy()
        for x in range(0, len(bra_indices), 2):
            S[[bra_indices[x], bra_indices[x+1]],:] = S[[bra_indices[x+1], bra_indices[x]],:]
        for y in range(0, len(ket_indices), 2):
            S[:,[ket_indices[y], ket_indices[y+1]]] = S[:,[ket_indices[y+1], ket_indices[y]]]

        det_S = np.linalg.det(S[0:nocc,0:nocc])

        return det_S



    def compute_normalization(self, alpha, beta, normalization):
        """Compute wavefunction normalization factors for the given displacement pair."""
        # Compute normalization factors.
        if self.parameters['method'] == 'RHF' or normalization == 'intermediate':
            N = 1
            N_np = 1
            N_nn = 1
            N_mp = 1
            N_mn = 1

        elif normalization == 'full' and self.parameters['method'] == 'CISD_SO':
            N = 1 / np.sqrt(self.unperturbed_T[0]**2 + oe.contract('ia,ia->', np.conjugate(self.unperturbed_T[1]), self.unperturbed_T[1]) + 0.25 * oe.contract('ijab,ijab->', np.conjugate(self.unperturbed_T[2]), self.unperturbed_T[2]))
            N_np = 1 / np.sqrt(self.nuc_pos_T[alpha][0]**2 + oe.contract('ia,ia->', np.conjugate(self.nuc_pos_T[alpha][1]), self.nuc_pos_T[alpha][1]) + 0.25 * oe.contract('ijab,ijab->', np.conjugate(self.nuc_pos_T[alpha][2]), self.nuc_pos_T[alpha][2]))
            N_nn = 1 / np.sqrt(self.nuc_neg_T[alpha][0]**2 + oe.contract('ia,ia->', np.conjugate(self.nuc_neg_T[alpha][1]), self.nuc_neg_T[alpha][1]) + 0.25 * oe.contract('ijab,ijab->', np.conjugate(self.nuc_neg_T[alpha][2]), self.nuc_neg_T[alpha][2]))
            N_mp = 1 / np.sqrt(self.field_pos_T[beta][0]**2 + oe.contract('ia,ia->', np.conjugate(self.field_pos_T[beta][1]), self.field_pos_T[beta][1]) + 0.25 * oe.contract('ijab,ijab->', np.conjugate(self.field_pos_T[beta][2]), self.field_pos_T[beta][2]))
            N_mn = 1 / np.sqrt(self.field_neg_T[beta][0]**2 + oe.contract('ia,ia->', np.conjugate(self.field_neg_T[beta][1]), self.field_neg_T[beta][1]) + 0.25 * oe.contract('ijab,ijab->', np.conjugate(self.field_neg_T[beta][2]), self.field_neg_T[beta][2]))

        elif normalization == 'full' and self.parameters['method'] != 'CISD_SO':
            N = 1 / np.sqrt(self.unperturbed_T[0]**2 + 0.25 * oe.contract('ijab,ijab->', np.conjugate(self.unperturbed_T[2]), self.unperturbed_T[2]))
            N_np = 1 / np.sqrt(self.nuc_pos_T[alpha][0]**2 + 0.25 * oe.contract('ijab,ijab->', np.conjugate(self.nuc_pos_T[alpha][2]), self.nuc_pos_T[alpha][2]))
            N_nn = 1 / np.sqrt(self.nuc_neg_T[alpha][0]**2 + 0.25 * oe.contract('ijab,ijab->', np.conjugate(self.nuc_neg_T[alpha][2]), self.nuc_neg_T[alpha][2]))
            N_mp = 1 / np.sqrt(self.field_pos_T[beta][0]**2 + 0.25 * oe.contract('ijab,ijab->', np.conjugate(self.field_pos_T[beta][2]), self.field_pos_T[beta][2]))
            N_mn = 1 / np.sqrt(self.field_neg_T[beta][0]**2 + 0.25 * oe.contract('ijab,ijab->', np.conjugate(self.field_neg_T[beta][2]), self.field_neg_T[beta][2]))

        return N, N_np, N_nn, N_mp, N_mn



    def compute_SO_I_00(self, alpha, beta, normalization):
        """Return the HF (reference/reference) contribution in the SO basis."""
        # Compute the Hartree-Fock determinant in the spin-orbital basis.
        N, N_np, N_nn, N_mp, N_mn = self.compute_normalization(alpha, beta, normalization)

        if self.parameters['method'] == 'RHF':
            self.overlap_pp[alpha][beta] = compute_so_overlap(self.nbf, self.overlap_pp[alpha][beta])
            self.overlap_pn[alpha][beta] = compute_so_overlap(self.nbf, self.overlap_pn[alpha][beta])
            self.overlap_np[alpha][beta] = compute_so_overlap(self.nbf, self.overlap_np[alpha][beta])
            self.overlap_nn[alpha][beta] = compute_so_overlap(self.nbf, self.overlap_nn[alpha][beta])

        det_S_pp = self.compute_SO_det(self.overlap_pp[alpha][beta], [], [])
        det_S_pn = self.compute_SO_det(self.overlap_pn[alpha][beta], [], [])
        det_S_np = self.compute_SO_det(self.overlap_np[alpha][beta], [], [])
        det_S_nn = self.compute_SO_det(self.overlap_nn[alpha][beta], [], [])

        # Compute the HF term.
        I = det_S_pp * N_np * N_mp - det_S_pn * N_np * N_mn - det_S_np * N_nn * N_mp + det_S_nn * N_nn * N_mn

        return self.finite_difference_factor * I.imag



    def compute_SO_I_0D(self, alpha, beta, normalization):
        """Return the reference/doubles contribution in the SO basis."""
        # Compute the reference/doubles determinants in the spin-orbital basis.
        N, N_np, N_nn, N_mp, N_mn = self.compute_normalization(alpha, beta, normalization)

        nocc = 2 * self.ndocc
        nbf = 2 * self.nbf
        I = 0
        for i in range(0, nocc):
            for a in range(nocc, nbf):
                for j in range(0, nocc):
                    for b in range(nocc, nbf):
                        # < d0/dR | ijab >
                        det_S_pu = self.compute_SO_det(self.overlap_pu[alpha], [], [i,a,j,b])
                        det_S_nu = self.compute_SO_det(self.overlap_nu[alpha], [], [i,a,j,b])

                        # < d0/dR | dijab/dF >
                        det_S_pp = self.compute_SO_det(self.overlap_pp[alpha][beta], [], [i,a,j,b])
                        det_S_pn = self.compute_SO_det(self.overlap_pn[alpha][beta], [], [i,a,j,b])
                        det_S_np = self.compute_SO_det(self.overlap_np[alpha][beta], [], [i,a,j,b])
                        det_S_nn = self.compute_SO_det(self.overlap_nn[alpha][beta], [], [i,a,j,b])

                        # dt_ijab / dF
                        t2_dF = self.field_pos_T[beta][2][i][j][a-nocc][b-nocc] - self.field_neg_T[beta][2][i][j][a-nocc][b-nocc]

                        # t_ijab
                        t2 = self.unperturbed_T[2][i][j][a-nocc][b-nocc]

                        I += 0.25 * t2_dF * (det_S_pu * N_np * N - det_S_nu * N_nn * N)
                        I += 0.25 * t2 * (det_S_pp * N_np * N_mp - det_S_pn * N_np * N_mn - det_S_np * N_nn * N_mp + det_S_nn * N_nn * N_mn)

        return self.finite_difference_factor * I.imag



    def compute_SO_I_D0(self, alpha, beta, normalization):
        """Return the doubles/reference contribution in the SO basis."""
        # Compute the doubles/reference determinants in the spin-orbital basis.
        N, N_np, N_nn, N_mp, N_mn = self.compute_normalization(alpha, beta, normalization)

        nocc = 2 * self.ndocc
        nbf = 2 * self.nbf
        I = 0
        for i in range(0, nocc):
            for a in range(nocc, nbf):
                for j in range(0, nocc):
                    for b in range(nocc, nbf):
                        # < ijab | d0/dF >
                        det_S_up = self.compute_SO_det(self.overlap_up[beta], [i,a,j,b], [])
                        det_S_un = self.compute_SO_det(self.overlap_un[beta], [i,a,j,b], [])

                        # < dijab/dR | d0/dF >
                        det_S_pp = self.compute_SO_det(self.overlap_pp[alpha][beta], [i,a,j,b], [])
                        det_S_pn = self.compute_SO_det(self.overlap_pn[alpha][beta], [i,a,j,b], [])
                        det_S_np = self.compute_SO_det(self.overlap_np[alpha][beta], [i,a,j,b], [])
                        det_S_nn = self.compute_SO_det(self.overlap_nn[alpha][beta], [i,a,j,b], [])

                        # dt_ijab / dR
                        t2_dR = np.conjugate(self.nuc_pos_T[alpha][2][i][j][a-nocc][b-nocc] - self.nuc_neg_T[alpha][2][i][j][a-nocc][b-nocc])

                        # t_ijab
                        t2_conj = np.conjugate(self.unperturbed_T[2][i][j][a-nocc][b-nocc])

                        I += 0.25 * t2_dR * (det_S_up * N * N_mp - det_S_un * N * N_mn)
                        I += 0.25 * t2_conj * (det_S_pp * N_np * N_mp - det_S_pn * N_np * N_mn - det_S_np * N_nn * N_mp + det_S_nn * N_nn * N_mn)

        return self.finite_difference_factor * I.imag    



    def compute_SO_I_DD(self, alpha, beta, normalization):
        """Return the doubles/doubles contribution in the SO basis."""
        # Compute the doubles/doubles determinants in the spin-orbital basis.
        N, N_np, N_nn, N_mp, N_mn = self.compute_normalization(alpha, beta, normalization)

        nocc = 2 * self.ndocc
        nbf = 2 * self.nbf
        I = 0
        for i in range(0, nocc):
            for a in range(nocc, nbf):
                for j in range(0, nocc):
                    for b in range(nocc, nbf):
                        for k in range(0, nocc):
                            for c in range(nocc, nbf):
                                for l in range(0, nocc):
                                    for d in range(nocc, nbf):
                                        # < ijab | klcd >
                                        det_S_uu = self.compute_SO_det(self.overlap_uu, [i,a,j,b], [k,c,l,d])

                                        # < dijab/dR | klcd >
                                        det_S_pu = self.compute_SO_det(self.overlap_pu[alpha], [i,a,j,b], [k,c,l,d])
                                        det_S_nu = self.compute_SO_det(self.overlap_nu[alpha], [i,a,j,b], [k,c,l,d])

                                        # < ijab | dklcd/dF >
                                        det_S_up = self.compute_SO_det(self.overlap_up[beta], [i,a,j,b], [k,c,l,d])
                                        det_S_un = self.compute_SO_det(self.overlap_un[beta], [i,a,j,b], [k,c,l,d])

                                        # < dijab/dR | dklcd/dF >
                                        det_S_pp = self.compute_SO_det(self.overlap_pp[alpha][beta], [i,a,j,b], [k,c,l,d])
                                        det_S_pn = self.compute_SO_det(self.overlap_pn[alpha][beta], [i,a,j,b], [k,c,l,d])
                                        det_S_np = self.compute_SO_det(self.overlap_np[alpha][beta], [i,a,j,b], [k,c,l,d])
                                        det_S_nn = self.compute_SO_det(self.overlap_nn[alpha][beta], [i,a,j,b], [k,c,l,d])

                                        # dt_ijab / dR
                                        t2_dR = np.conjugate(self.nuc_pos_T[alpha][2][i][j][a-nocc][b-nocc] - self.nuc_neg_T[alpha][2][i][j][a-nocc][b-nocc])

                                        # dt_klcd / dF
                                        t2_dF = self.field_pos_T[beta][2][k][l][c-nocc][d-nocc] - self.field_neg_T[beta][2][k][l][c-nocc][d-nocc]

                                        # t_ijab
                                        t2_conj = np.conjugate(self.unperturbed_T[2][i][j][a-nocc][b-nocc])

                                        # t_klcd
                                        t2 = self.unperturbed_T[2][k][l][c-nocc][d-nocc]

                                        I += 0.25**2 * t2_dR * t2_dF * (det_S_uu * N * N)
                                        I += 0.25**2 * t2_dR * t2 * (det_S_up * N * N_mp - det_S_un * N * N_mn)
                                        I += 0.25**2 * t2_conj * t2_dF * (det_S_pu * N_np * N - det_S_nu * N_nn * N)
                                        I += 0.25**2 * t2_conj * t2 * (det_S_pp * N_np * N_mp - det_S_pn * N_np * N_mn - det_S_np * N_nn * N_mp + det_S_nn * N_nn * N_mn)

        return self.finite_difference_factor * I.imag



    def compute_SO_I_0S(self, alpha, beta, normalization):
        """Return the reference/singles contribution in the SO basis."""
        # Compute the reference/singles determinants in the spin-orbital basis.
        N, N_np, N_nn, N_mp, N_mn = self.compute_normalization(alpha, beta, normalization)

        nocc = 2 * self.ndocc
        nbf = 2 * self.nbf
        I = 0 
        for i in range(0, nocc):
            for a in range(nocc, nbf):
                # < d0/dR | ia >
                det_S_pu = self.compute_SO_det(self.overlap_pu[alpha], [], [i,a])
                det_S_nu = self.compute_SO_det(self.overlap_nu[alpha], [], [i,a])

                # < d0/dR | dia/dF >
                det_S_pp = self.compute_SO_det(self.overlap_pp[alpha][beta], [], [i,a])
                det_S_pn = self.compute_SO_det(self.overlap_pn[alpha][beta], [], [i,a])
                det_S_np = self.compute_SO_det(self.overlap_np[alpha][beta], [], [i,a])
                det_S_nn = self.compute_SO_det(self.overlap_nn[alpha][beta], [], [i,a])

                # dt_ia / dF
                t1_dF = self.field_pos_T[beta][1][i][a-nocc] - self.field_neg_T[beta][1][i][a-nocc]

                # t_ia
                t1 = self.unperturbed_T[1][i][a-nocc]

                I += t1_dF * (det_S_pu * N_np * N - det_S_nu * N_nn * N)
                I += t1 * (det_S_pp * N_np * N_mp - det_S_pn * N_np * N_mn - det_S_np * N_nn * N_mp + det_S_nn * N_nn * N_mn)

        return self.finite_difference_factor * I.imag



    def compute_SO_I_S0(self, alpha, beta, normalization):
        """Return the singles/reference contribution in the SO basis."""
        # Compute the singles/reference determinants in the spin-orbital basis.
        N, N_np, N_nn, N_mp, N_mn = self.compute_normalization(alpha, beta, normalization)

        nocc = 2 * self.ndocc
        nbf = 2 * self.nbf
        I = 0 
        for i in range(0, nocc):
            for a in range(nocc, nbf):
                # < ia | d0/dF >
                det_S_up = self.compute_SO_det(self.overlap_up[beta], [i,a], []) 
                det_S_un = self.compute_SO_det(self.overlap_un[beta], [i,a], []) 

                # < dia/dR | d0/dF >
                det_S_pp = self.compute_SO_det(self.overlap_pp[alpha][beta], [i,a], [])
                det_S_pn = self.compute_SO_det(self.overlap_pn[alpha][beta], [i,a], [])
                det_S_np = self.compute_SO_det(self.overlap_np[alpha][beta], [i,a], [])
                det_S_nn = self.compute_SO_det(self.overlap_nn[alpha][beta], [i,a], [])

                # dt_ia / dR
                t1_dR = np.conjugate(self.nuc_pos_T[alpha][1][i][a-nocc] - self.nuc_neg_T[alpha][1][i][a-nocc])

                # t_ia
                t1_conj = np.conjugate(self.unperturbed_T[1][i][a-nocc])

                I += t1_dR * (det_S_up * N * N_mp - det_S_un * N * N_mn)
                I += t1_conj * (det_S_pp * N_np * N_mp - det_S_pn * N_np * N_mn - det_S_np * N_nn * N_mp + det_S_nn * N_nn * N_mn)

        return self.finite_difference_factor * I.imag



    def compute_SO_I_SS(self, alpha, beta, normalization):
        """Return the singles/singles contribution in the SO basis."""
        # Compute the singles/singles determinants in the spin-orbital basis.
        N, N_np, N_nn, N_mp, N_mn = self.compute_normalization(alpha, beta, normalization)

        nocc = 2 * self.ndocc
        nbf = 2 * self.nbf
        I = 0
        for i in range(0, nocc):
            for a in range(nocc, nbf):
                for k in range(0, nocc):
                    for c in range(nocc, nbf):
                        # < ia | kc >
                        det_S_uu = self.compute_SO_det(self.overlap_uu, [i,a], [k,c])

                        # < dia/dR | kc >
                        det_S_pu = self.compute_SO_det(self.overlap_pu[alpha], [i,a], [k,c])
                        det_S_nu = self.compute_SO_det(self.overlap_nu[alpha], [i,a], [k,c])

                        # < ia | dkc/dF >
                        det_S_up = self.compute_SO_det(self.overlap_up[beta], [i,a], [k,c])
                        det_S_un = self.compute_SO_det(self.overlap_un[beta], [i,a], [k,c])

                        # < dia/dR | dkc/dF >
                        det_S_pp = self.compute_SO_det(self.overlap_pp[alpha][beta], [i,a], [k,c])
                        det_S_pn = self.compute_SO_det(self.overlap_pn[alpha][beta], [i,a], [k,c])
                        det_S_np = self.compute_SO_det(self.overlap_np[alpha][beta], [i,a], [k,c])
                        det_S_nn = self.compute_SO_det(self.overlap_nn[alpha][beta], [i,a], [k,c])

                        # dt_ia / dR
                        t1_dR = np.conjugate(self.nuc_pos_T[alpha][1][i][a-nocc] - self.nuc_neg_T[alpha][1][i][a-nocc])

                        # dt_kc / dF
                        t1_dF = self.field_pos_T[beta][1][k][c-nocc] - self.field_neg_T[beta][1][k][c-nocc]

                        # t_ia
                        t1_conj = np.conjugate(self.unperturbed_T[1][i][a-nocc])

                        # t_kc
                        t1 = self.unperturbed_T[1][k][c-nocc]

                        I += t1_dR * t1_dF * (det_S_uu * N * N)
                        I += t1_dR * t1 * (det_S_up * N * N_mp - det_S_un * N * N_mn)
                        I += t1_conj * t1_dF * (det_S_pu * N_np * N - det_S_nu * N_nn * N)
                        I += t1_conj * t1 * (det_S_pp * N_np * N_mp - det_S_pn * N_np * N_mn - det_S_np * N_nn * N_mp + det_S_nn * N_nn * N_mn)

        return self.finite_difference_factor * I.imag



    def compute_SO_I_SD(self, alpha, beta, normalization):
        """Return the singles/doubles contribution in the SO basis."""
        # Compute the singles/doubles determinants in the spin-orbital basis.
        N, N_np, N_nn, N_mp, N_mn = self.compute_normalization(alpha, beta, normalization)

        nocc = 2 * self.ndocc
        nbf = 2 * self.nbf
        I = 0
        for i in range(0, nocc):
            for a in range(nocc, nbf):
                for k in range(0, nocc):
                    for c in range(nocc, nbf):
                        for l in range(0, nocc):
                            for d in range(nocc, nbf):
                                # < ia | klcd >
                                det_S_uu = self.compute_SO_det(self.overlap_uu, [i,a], [k,c,l,d])

                                # < dia/dR | klcd >
                                det_S_pu = self.compute_SO_det(self.overlap_pu[alpha], [i,a], [k,c,l,d])
                                det_S_nu = self.compute_SO_det(self.overlap_nu[alpha], [i,a], [k,c,l,d])

                                # < ia | dklcd/dF >
                                det_S_up = self.compute_SO_det(self.overlap_up[beta], [i,a], [k,c,l,d])
                                det_S_un = self.compute_SO_det(self.overlap_un[beta], [i,a], [k,c,l,d])

                                # < dia/dR | dklcd/dF >
                                det_S_pp = self.compute_SO_det(self.overlap_pp[alpha][beta], [i,a], [k,c,l,d])
                                det_S_pn = self.compute_SO_det(self.overlap_pn[alpha][beta], [i,a], [k,c,l,d])
                                det_S_np = self.compute_SO_det(self.overlap_np[alpha][beta], [i,a], [k,c,l,d])
                                det_S_nn = self.compute_SO_det(self.overlap_nn[alpha][beta], [i,a], [k,c,l,d])

                                # dt_ia / dR
                                t1_dR = np.conjugate(self.nuc_pos_T[alpha][1][i][a-nocc] - self.nuc_neg_T[alpha][1][i][a-nocc])

                                # dt_klcd / dF
                                t2_dF = self.field_pos_T[beta][2][k][l][c-nocc][d-nocc] - self.field_neg_T[beta][2][k][l][c-nocc][d-nocc]

                                # t_ia
                                t1_conj = np.conjugate(self.unperturbed_T[1][i][a-nocc])

                                # t_klcd
                                t2 = self.unperturbed_T[2][k][l][c-nocc][d-nocc]

                                I += 0.25 * t1_dR * t2_dF * (det_S_uu * N * N)
                                I += 0.25 * t1_dR * t2 * (det_S_up * N * N_mp - det_S_un * N * N_mn)
                                I += 0.25 * t1_conj * t2_dF * (det_S_pu * N_np * N - det_S_nu * N_nn * N)
                                I += 0.25 * t1_conj * t2 * (det_S_pp * N_np * N_mp - det_S_pn * N_np * N_mn - det_S_np * N_nn * N_mp + det_S_nn * N_nn * N_mn)


        return self.finite_difference_factor * I.imag



    def compute_SO_I_DS(self, alpha, beta, normalization):
        """Return the doubles/singles contribution in the SO basis."""
        # Compute the doubles/singles determinants in the spin-orbital basis.
        N, N_np, N_nn, N_mp, N_mn = self.compute_normalization(alpha, beta, normalization)

        nocc = 2 * self.ndocc
        nbf = 2 * self.nbf
        I = 0
        for i in range(0, nocc):
            for a in range(nocc, nbf):
                for j in range(0, nocc):
                    for b in range(nocc, nbf):
                        for k in range(0, nocc):
                            for c in range(nocc, nbf):
                                # < ijab | kc >
                                det_S_uu = self.compute_SO_det(self.overlap_uu, [i,a,j,b], [k,c])

                                # < dijab/dR | kc >
                                det_S_pu = self.compute_SO_det(self.overlap_pu[alpha], [i,a,j,b], [k,c])
                                det_S_nu = self.compute_SO_det(self.overlap_nu[alpha], [i,a,j,b], [k,c])

                                # < ijab | dkc/dF >
                                det_S_up = self.compute_SO_det(self.overlap_up[beta], [i,a,j,b], [k,c])
                                det_S_un = self.compute_SO_det(self.overlap_un[beta], [i,a,j,b], [k,c])

                                # < dijab/dR | dkc/dF >
                                det_S_pp = self.compute_SO_det(self.overlap_pp[alpha][beta], [i,a,j,b], [k,c])
                                det_S_pn = self.compute_SO_det(self.overlap_pn[alpha][beta], [i,a,j,b], [k,c])
                                det_S_np = self.compute_SO_det(self.overlap_np[alpha][beta], [i,a,j,b], [k,c])
                                det_S_nn = self.compute_SO_det(self.overlap_nn[alpha][beta], [i,a,j,b], [k,c])

                                # dt_ijab / dR
                                t2_dR = np.conjugate(self.nuc_pos_T[alpha][2][i][j][a-nocc][b-nocc] - self.nuc_neg_T[alpha][2][i][j][a-nocc][b-nocc])

                                # dt_kc / dF
                                t1_dF = self.field_pos_T[beta][1][k][c-nocc] - self.field_neg_T[beta][1][k][c-nocc]

                                # t_ijab
                                t2_conj = np.conjugate(self.unperturbed_T[2][i][j][a-nocc][b-nocc])

                                # t_kc
                                t1 = self.unperturbed_T[1][k][c-nocc]

                                I += 0.25 * t2_dR * t1_dF * (det_S_uu * N * N)
                                I += 0.25 * t2_dR * t1 * (det_S_up * N * N_mp - det_S_un * N * N_mn)
                                I += 0.25 * t2_conj * t1_dF * (det_S_pu * N_np * N - det_S_nu * N_nn * N)
                                I += 0.25 * t2_conj * t1 * (det_S_pp * N_np * N_mp - det_S_pn * N_np * N_mn - det_S_np * N_nn * N_mp + det_S_nn * N_nn * N_mn)

        return self.finite_difference_factor * I.imag



    def compute_SO_element(self, alpha, beta, normalization='full'):
        """Compute the electronic part of one tensor element (alpha, beta) in the spin-orbital basis.

        Sums all determinant contributions (HF, singles, doubles) appropriate
        for the method specified in ``parameters['method']``.

        Parameters
        ----------
        alpha : int
            Nuclear displacement index (0 to 3*natom - 1).
        beta : int
            Field direction index (0, 1, or 2).
        normalization : {'full', 'intermediate'}, optional
            Wavefunction normalization convention (default ``'full'``).

        Returns
        -------
        float
            overlap_prefactor / (4 h_R h_F) times the imaginary part of the central-difference overlap sum.
        """
        t0 = time.time()
        # Compute the HF term.
        I_00 = self.compute_SO_I_00(alpha, beta, normalization)

        # Add doubles contribution (for MP2, CID, and CISD).
        if self.parameters['method'] != 'RHF': 
            I_0D = self.compute_SO_I_0D(alpha, beta, normalization)
            I_D0 = self.compute_SO_I_D0(alpha, beta, normalization)
            I_DD = self.compute_SO_I_DD(alpha, beta, normalization)
        else:
            I_0D = 0
            I_D0 = 0
            I_DD = 0

        # Add singles contribution (for CISD).
        if self.parameters['method'] == 'CISD_SO':
            I_0S = self.compute_SO_I_0S(alpha, beta, normalization)
            I_S0 = self.compute_SO_I_S0(alpha, beta, normalization)
            I_SS = self.compute_SO_I_SS(alpha, beta, normalization)
            I_SD = self.compute_SO_I_SD(alpha, beta, normalization)
            I_DS = self.compute_SO_I_DS(alpha, beta, normalization)
        else:
            I_0S = 0 
            I_S0 = 0 
            I_SS = 0 
            I_SD = 0 
            I_DS = 0

        I = I_00 + I_0D + I_D0 + I_DD + I_0S + I_S0 + I_SS + I_SD + I_DS

        t1 =time.time()
        print(f"{self.perturbation.name} element computed in {t1-t0} seconds.")

        return I



    def compute_all_dets(self, overlap):
        """Pre-compute all row/column-swapped occupied-block determinants needed for spatial AATs."""
        # Setting up occupied and virtual spaces.
        nf = self.nfzc
        no = self.ndocc
        nv = self.nbf - self.ndocc

        # Computes all the determinants required from the row and column swappings.
        S = np.copy(overlap)

        # Initialize determinant matrices.
        det_ia_S = np.zeros((no-nf, nv), dtype='cdouble')
        det_S_kc = np.zeros((no-nf, nv), dtype='cdouble')
        det_iajb_S = np.zeros((no-nf, nv, no-nf, nv), dtype='cdouble')
        det_S_kcld = np.zeros((no-nf, nv, no-nf, nv), dtype='cdouble')
        det_ia_S_kc = np.zeros((no-nf, nv, no-nf, nv), dtype='cdouble')
        det_iajb_S_kc = np.zeros((no-nf, nv, no-nf, nv, no-nf, nv), dtype='cdouble')
        det_ia_S_kcld = np.zeros((no-nf, nv, no-nf, nv, no-nf, nv), dtype='cdouble')
        det_iajb_S_kcld = np.zeros((no-nf, nv, no-nf, nv, no-nf, nv, no-nf, nv), dtype='cdouble')

        # Determinant of the initial overlap.
        det_S = np.linalg.det(S[0:no, 0:no])

        # Swap indices and compute determinants.
        for i in range(nf, no):
            for a in range(0, nv):
                ia_S = np.copy(S)
                ia_S[[i, a + no],:] = ia_S[[a + no, i],:]
                det_ia_S[i-nf][a] = np.linalg.det(ia_S[0:no, 0:no])
                S_kc = np.copy(S)
                S_kc[:,[i, a + no]] = S_kc[:,[a + no, i]]
                det_S_kc[i-nf][a] = np.linalg.det(S_kc[0:no, 0:no])

                for j in range(i+1, no):
                    for b in range(a+1, nv):
                        iajb_S = np.copy(ia_S)
                        iajb_S[[j, b + no],:] = iajb_S[[b + no, j],:]
                        det_iajb_S[i-nf][a][j-nf][b] = np.linalg.det(iajb_S[0:no, 0:no])
                        S_kcld = np.copy(S_kc)
                        S_kcld[:,[j, b + no]] = S_kcld[:,[b + no, j]]
                        det_S_kcld[i-nf][a][j-nf][b] = np.linalg.det(S_kcld[0:no, 0:no])

                        for k in range(nf, no):
                            for c in range(0, nv):
                                iajb_S_kc = np.copy(iajb_S)
                                iajb_S_kc[:,[k, c + no]] = iajb_S_kc[:,[c + no, k]]
                                det_iajb_S_kc[i-nf][a][j-nf][b][k-nf][c] = np.linalg.det(iajb_S_kc[0:no, 0:no])
                                ia_S_kcld = np.copy(S_kcld)
                                ia_S_kcld[[k, c + no],:] = ia_S_kcld[[c + no, k],:]
                                det_ia_S_kcld[i-nf][a][j-nf][b][k-nf][c] = np.linalg.det(ia_S_kcld[0:no, 0:no])

                                for l in range(k+1, no):
                                    for d in range(c+1, nv):
                                        iajb_S_kcld = np.copy(iajb_S_kc)
                                        iajb_S_kcld[:,[l, d + no]] = iajb_S_kcld[:,[d + no, l]]
                                        det_iajb_S_kcld[i-nf][a][j-nf][b][k-nf][c][l-nf][d] = np.linalg.det(iajb_S_kcld[0:no, 0:no])

                for k in range(nf, no):
                    for c in range(0, nv):
                        ia_S_kc = np.copy(ia_S)
                        ia_S_kc[:,[k, c + no]] = ia_S_kc[:,[c + no, k]]
                        det_ia_S_kc[i-nf][a][k-nf][c] = np.linalg.det(ia_S_kc[0:no, 0:no])

        det_iajb_S = det_iajb_S - np.swapaxes(det_iajb_S,0,2) - np.swapaxes(det_iajb_S,1,3) + np.swapaxes(np.swapaxes(det_iajb_S,0,2),1,3)
        det_S_kcld = det_S_kcld - np.swapaxes(det_S_kcld,0,2) - np.swapaxes(det_S_kcld,1,3) + np.swapaxes(np.swapaxes(det_S_kcld,0,2),1,3)
        det_iajb_S_kc = det_iajb_S_kc - np.swapaxes(det_iajb_S_kc,0,2) - np.swapaxes(det_iajb_S_kc,1,3) + np.swapaxes(np.swapaxes(det_iajb_S_kc,0,2),1,3)
        det_ia_S_kcld = det_ia_S_kcld - np.swapaxes(det_ia_S_kcld,0,2) - np.swapaxes(det_ia_S_kcld,1,3) + np.swapaxes(np.swapaxes(det_ia_S_kcld,0,2),1,3)
        # det_ia_S_kcld = [k][c][l][d][i][a] original
        # det_ia_S_kcld = [i][c][l][d][k][a] np.swapaxes(0,4)
        # det_ia_S_kcld = [i][a][l][d][k][c] np.swapaxes(1,5)
        # det_ia_S_kcld = [i][a][k][d][l][c] np.swapaxes(2,4)
        # det_ia_S_kcld = [i][a][k][c][l][d] np.swapaxes(3,5)
        det_ia_S_kcld = np.swapaxes(np.swapaxes(np.swapaxes(np.swapaxes(det_ia_S_kcld,0,4),1,5),2,4),3,5)
        det_iajb_S_kcld = det_iajb_S_kcld - np.swapaxes(det_iajb_S_kcld,0,2) - np.swapaxes(det_iajb_S_kcld,1,3) - np.swapaxes(det_iajb_S_kcld,4,6) - np.swapaxes(det_iajb_S_kcld,5,7) + np.swapaxes(np.swapaxes(det_iajb_S_kcld,0,2),1,3) + np.swapaxes(np.swapaxes(det_iajb_S_kcld,4,6),5,7) + np.swapaxes(np.swapaxes(det_iajb_S_kcld,0,2),4,6) + np.swapaxes(np.swapaxes(det_iajb_S_kcld,1,3),5,7) + np.swapaxes(np.swapaxes(det_iajb_S_kcld,0,2),5,7) + np.swapaxes(np.swapaxes(det_iajb_S_kcld,1,3),4,6) - np.swapaxes(np.swapaxes(np.swapaxes(det_iajb_S_kcld,0,2),1,3),4,6) - np.swapaxes(np.swapaxes(np.swapaxes(det_iajb_S_kcld,0,2),1,3),5,7) - np.swapaxes(np.swapaxes(np.swapaxes(det_iajb_S_kcld,0,2),4,6),5,7) - np.swapaxes(np.swapaxes(np.swapaxes(det_iajb_S_kcld,1,3),4,6),5,7) + np.swapaxes(np.swapaxes(np.swapaxes(np.swapaxes(det_iajb_S_kcld,0,2),1,3),4,6),5,7)

        return det_S, det_ia_S, det_S_kc, det_iajb_S, det_S_kcld, det_ia_S_kc, det_iajb_S_kc, det_ia_S_kcld, det_iajb_S_kcld



    def compute_spatial_element(self, alpha, beta, normalization='full'):
        """
        Compute the atomic axial tensors from the spatial orbital basis.
        """
        t0 = time.time()
        # Setting up normalization factors.
        N, N_np, N_nn, N_mp, N_mn = self.compute_spatial_normalization(alpha, beta, normalization)

        # Compute the HF term.
        S_pp = np.linalg.det(self.overlap_pp[alpha][beta][0:self.ndocc,0:self.ndocc])**2
        S_pn = np.linalg.det(self.overlap_pn[alpha][beta][0:self.ndocc,0:self.ndocc])**2
        S_np = np.linalg.det(self.overlap_np[alpha][beta][0:self.ndocc,0:self.ndocc])**2
        S_nn = np.linalg.det(self.overlap_nn[alpha][beta][0:self.ndocc,0:self.ndocc])**2

        I_00 = S_pp * N_np * N_mp - S_pn * N_np * N_mn - S_np * N_nn * N_mp + S_nn * N_nn * N_mn
        I_S0 = 0
        I_0S = 0
        I_D0 = 0
        I_0D = 0
        I_SS = 0
        I_DS = 0
        I_SD = 0
        I_DD = 0

        if self.parameters['method'] != 'RHF':
            if self.parameters['method'] == 'CISD':
                # t_ia
                t1 = self.unperturbed_T[1]

                # dt_ia / dF
                t1_dF = self.field_pos_T[beta][1] - self.field_neg_T[beta][1]

                # t_ia*
                t1_conj = np.conjugate(t1)

                # dt_ijab / dR
                t1_dR = np.conjugate(self.nuc_pos_T[alpha][1] - self.nuc_neg_T[alpha][1])

            # t_ijab
            t2 = self.unperturbed_T[2]

            # dt_ijab / dF
            t2_dF = self.field_pos_T[beta][2] - self.field_neg_T[beta][2]

            # t_ijab*
            t2_conj = np.conjugate(t2)

            # dt_ijab / dR
            t2_dR = np.conjugate(self.nuc_pos_T[alpha][2] - self.nuc_neg_T[alpha][2])

            # Unperturbed / Unperturbed
            S_uu, ia_S_uu, S_kc_uu, iajb_S_uu, S_kcld_uu, ia_S_kc_uu, iajb_S_kc_uu, ia_S_kcld_uu, iajb_S_kcld_uu = self.compute_all_dets(self.overlap_uu)

            if self.parameters['method'] == 'CISD':
                # dt_ia/dR dt_kc/dF < ia | kc >
                I_SS += 2 * oe.contract('ia,kc,iakc->', t1_dR, t1_dF, ia_S_kc_uu) * S_uu * N * N
                I_SS += 2 * oe.contract('ia,ia->', t1_dR, ia_S_uu) * oe.contract('kc,kc->', t1_dF, S_kc_uu) * N * N

                # dt_ijab/dR dt_kc/dF < ijab | kc >
                I_DS += 0.5 * oe.contract('ijab,kc,iajbkc->', t2_dR - np.swapaxes(t2_dR, 2, 3), t1_dF, iajb_S_kc_uu) * S_uu * N * N
                I_DS += 0.5 * oe.contract('ijab,iajb->', t2_dR - np.swapaxes(t2_dR, 2, 3), iajb_S_uu) * oe.contract('kc,kc->', t1_dF, S_kc_uu) * N * N
                I_DS += 2 * oe.contract('ijab,kc,iakc,jb->', t2_dR, t1_dF, ia_S_kc_uu, ia_S_uu) * N * N

                # dt_ia/dR dt_klcd/dF < ia | klcd >
                I_SD += 0.5 * oe.contract('ia,klcd,iakcld->', t1_dR, t2_dF - np.swapaxes(t2_dF, 2, 3), ia_S_kcld_uu) * S_uu * N * N
                I_SD += 0.5 * oe.contract('ia,ia->', t1_dR, ia_S_uu) * oe.contract('klcd,kcld->', t2_dF - np.swapaxes(t2_dF, 2, 3), S_kcld_uu) * N * N
                I_SD += 2 * oe.contract('ia,klcd,iakc,ld->', t1_dR, t2_dF, ia_S_kc_uu, S_kc_uu) * N * N

            # dt_ijab/dR dt_klcd/dF < ijab | klcd >
            I_DD += 0.125 * oe.contract('ijab,klcd,iajbkcld->', t2_dR - np.swapaxes(t2_dR, 2, 3), t2_dF - np.swapaxes(t2_dF, 2, 3), iajb_S_kcld_uu) * S_uu * N * N
            I_DD += 0.125 * oe.contract('ijab,iajb->', t2_dR - np.swapaxes(t2_dR, 2, 3), iajb_S_uu) * oe.contract('klcd,kcld->', t2_dF - np.swapaxes(t2_dF, 2, 3), S_kcld_uu) * N * N
            I_DD += 0.125 * 4 * oe.contract('ijab,klcd,iajbkc,ld->', t2_dR - np.swapaxes(t2_dR, 2, 3), t2_dF, iajb_S_kc_uu, S_kc_uu) * N * N
            I_DD += 0.125 * 2 * oe.contract('ijab,klcd,iakcld,jb->', t2_dR, t2_dF - np.swapaxes(t2_dF, 2, 3), ia_S_kcld_uu, ia_S_uu) * N * N
            I_DD += 0.125 * 2 * oe.contract('ijab,klcd,ia,jbkcld->', t2_dR, t2_dF - np.swapaxes(t2_dF, 2, 3), ia_S_uu, ia_S_kcld_uu) * N * N
            I_DD += 0.125 * 2 * 4 * oe.contract('ijab,klcd,iakc,jbld->', t2_dR, t2_dF, ia_S_kc_uu, ia_S_kc_uu) * N * N
            del S_uu; del ia_S_uu; del S_kc_uu; del iajb_S_uu; del S_kcld_uu; del ia_S_kc_uu; del iajb_S_kc_uu; del ia_S_kcld_uu; del iajb_S_kcld_uu
            gc.collect()

            # Unperturbed / Positive
            S_up, ia_S_up, S_kc_up, iajb_S_up, S_kcld_up, ia_S_kc_up, iajb_S_kc_up, ia_S_kcld_up, iajb_S_kcld_up = self.compute_all_dets(self.overlap_up[beta])

            if self.parameters['method'] == 'CISD':
                # dt_ia/dR < ia | d0/dF >
                I_S0 += 2 * oe.contract('ia,ia->', t1_dR, ia_S_up) * S_up * N * N_mp

                # dt_ia/dR t_kc < ia | dkc/dF >
                I_SS += 2 * oe.contract('ia,kc,iakc->', t1_dR, t1, ia_S_kc_up) * S_up * N * N_mp
                I_SS += 2 * oe.contract('ia,ia->', t1_dR, ia_S_up) * oe.contract('kc,kc->', t1, S_kc_up) * N * N_mp

                # dt_ijab/dR t_kc < ijab | dkc/dF >
                I_DS += 0.5 * oe.contract('ijab,kc,iajbkc->', t2_dR - np.swapaxes(t2_dR, 2, 3), t1, iajb_S_kc_up) * S_up * N * N_mp
                I_DS += 0.5 * oe.contract('ijab,iajb->', t2_dR - np.swapaxes(t2_dR, 2, 3), iajb_S_up) * oe.contract('kc,kc->', t1, S_kc_up) * N * N_mp
                I_DS += 2 * oe.contract('ijab,kc,iakc,jb->', t2_dR, t1, ia_S_kc_up, ia_S_up) * N * N_mp

                # dt_ia/dR t_klcd < ia | dklcd/dF >
                I_SD += 0.5 * oe.contract('ia,klcd,iakcld->', t1_dR, t2 - np.swapaxes(t2, 2, 3), ia_S_kcld_up) * S_up * N * N_mp
                I_SD += 0.5 * oe.contract('ia,ia->', t1_dR, ia_S_up) * oe.contract('klcd,kcld->', t2 - np.swapaxes(t2, 2, 3), S_kcld_up) * N * N_mp
                I_SD += 2 * oe.contract('ia,klcd,iakc,ld->', t1_dR, t2, ia_S_kc_up, S_kc_up) * N * N_mp

            # dt_ijab/dR < ijab | d0/dF >
            I_D0 += 0.5 * oe.contract('ijab,iajb->', t2_dR - np.swapaxes(t2_dR, 2, 3), iajb_S_up) * S_up * N * N_mp
            I_D0 += oe.contract('jb,jb->', oe.contract('ijab,ia->jb', t2_dR, ia_S_up), ia_S_up) * N * N_mp

            # dt_ijab/dR t_klcd < ijab | dklcd/dF >
            I_DD += 0.125 * oe.contract('ijab,klcd,iajbkcld->', t2_dR - np.swapaxes(t2_dR, 2, 3), t2 - np.swapaxes(t2, 2, 3), iajb_S_kcld_up) * S_up * N * N_mp
            I_DD += 0.125 * oe.contract('ijab,iajb->', t2_dR - np.swapaxes(t2_dR, 2, 3), iajb_S_up) * oe.contract('klcd,kcld->', t2 - np.swapaxes(t2, 2, 3), S_kcld_up) * N * N_mp
            I_DD += 0.125 * 4 * oe.contract('ijab,klcd,iajbkc,ld->', t2_dR - np.swapaxes(t2_dR, 2, 3), t2, iajb_S_kc_up, S_kc_up) * N * N_mp
            I_DD += 0.125 * 2 * oe.contract('ijab,klcd,iakcld,jb->', t2_dR, t2 - np.swapaxes(t2, 2, 3), ia_S_kcld_up, ia_S_up) * N * N_mp
            I_DD += 0.125 * 2 * oe.contract('ijab,klcd,ia,jbkcld->', t2_dR, t2 - np.swapaxes(t2, 2, 3), ia_S_up, ia_S_kcld_up) * N * N_mp
            I_DD += 0.125 * 2 * 4 * oe.contract('ijab,klcd,iakc,jbld->', t2_dR, t2, ia_S_kc_up, ia_S_kc_up) * N * N_mp
            del S_up; del ia_S_up; del S_kc_up; del iajb_S_up; del S_kcld_up; del ia_S_kc_up; del iajb_S_kc_up; del ia_S_kcld_up; del iajb_S_kcld_up
            gc.collect()

            # Unperturbed / Negative
            S_un, ia_S_un, S_kc_un, iajb_S_un, S_kcld_un, ia_S_kc_un, iajb_S_kc_un, ia_S_kcld_un, iajb_S_kcld_un = self.compute_all_dets(self.overlap_un[beta])

            if self.parameters['method'] == 'CISD':
                # dt_ia/dR < ia | d0/dF >
                I_S0 -= 2 * oe.contract('ia,ia->', t1_dR, ia_S_un) * S_un * N * N_mn

                # dt_ia/dR t_kc < ia | dkc/dF >
                I_SS -= 2 * oe.contract('ia,kc,iakc->', t1_dR, t1, ia_S_kc_un) * S_un * N * N_mn
                I_SS -= 2 * oe.contract('ia,ia->', t1_dR, ia_S_un) * oe.contract('kc,kc->', t1, S_kc_un) * N * N_mn

                # dt_ijab/dR t_kc < ijab | dkc/dF >
                I_DS -= 0.5 * oe.contract('ijab,kc,iajbkc->', t2_dR - np.swapaxes(t2_dR, 2, 3), t1, iajb_S_kc_un) * S_un * N * N_mn
                I_DS -= 0.5 * oe.contract('ijab,iajb->', t2_dR - np.swapaxes(t2_dR, 2, 3), iajb_S_un) * oe.contract('kc,kc->', t1, S_kc_un) * N * N_mn
                I_DS -= 2 * oe.contract('ijab,kc,iakc,jb->', t2_dR, t1, ia_S_kc_un, ia_S_un) * N * N_mn

                # dt_ia/dR t_klcd < ia | dklcd/dF >
                I_SD -= 0.5 * oe.contract('ia,klcd,iakcld->', t1_dR, t2 - np.swapaxes(t2, 2, 3), ia_S_kcld_un) * S_un * N * N_mn
                I_SD -= 0.5 * oe.contract('ia,ia->', t1_dR, ia_S_un) * oe.contract('klcd,kcld->', t2 - np.swapaxes(t2, 2, 3), S_kcld_un) * N * N_mn
                I_SD -= 2 * oe.contract('ia,klcd,iakc,ld->', t1_dR, t2, ia_S_kc_un, S_kc_un) * N * N_mn

            # dt_ijab/dR < ijab | d0/dF >
            I_D0 -= 0.5 * oe.contract('ijab,iajb->', t2_dR - np.swapaxes(t2_dR, 2, 3), iajb_S_un) * S_un * N * N_mn
            I_D0 -= oe.contract('jb,jb->', oe.contract('ijab,ia->jb', t2_dR, ia_S_un), ia_S_un) * N * N_mn

            # dt_ijab/dR t_klcd < ijab | dklcd/dF >
            I_DD -= 0.125 * oe.contract('ijab,klcd,iajbkcld->', t2_dR - np.swapaxes(t2_dR, 2, 3), t2 - np.swapaxes(t2, 2, 3), iajb_S_kcld_un) * S_un * N * N_mn
            I_DD -= 0.125 * oe.contract('ijab,iajb->', t2_dR - np.swapaxes(t2_dR, 2, 3), iajb_S_un) * oe.contract('klcd,kcld->', t2 - np.swapaxes(t2, 2, 3), S_kcld_un) * N * N_mn
            I_DD -= 0.125 * 4 * oe.contract('ijab,klcd,iajbkc,ld->', t2_dR - np.swapaxes(t2_dR, 2, 3), t2, iajb_S_kc_un, S_kc_un) * N * N_mn
            I_DD -= 0.125 * 2 * oe.contract('ijab,klcd,iakcld,jb->', t2_dR, t2 - np.swapaxes(t2, 2, 3), ia_S_kcld_un, ia_S_un) * N * N_mn
            I_DD -= 0.125 * 2 * oe.contract('ijab,klcd,ia,jbkcld->', t2_dR, t2 - np.swapaxes(t2, 2, 3), ia_S_un, ia_S_kcld_un) * N * N_mn
            I_DD -= 0.125 * 2 * 4 * oe.contract('ijab,klcd,iakc,jbld->', t2_dR, t2, ia_S_kc_un, ia_S_kc_un) * N * N_mn
            del S_un; del ia_S_un; del S_kc_un; del iajb_S_un; del S_kcld_un; del ia_S_kc_un; del iajb_S_kc_un; del ia_S_kcld_un; del iajb_S_kcld_un
            gc.collect()

            # Positive / Unperturbed
            S_pu, ia_S_pu, S_kc_pu, iajb_S_pu, S_kcld_pu, ia_S_kc_pu, iajb_S_kc_pu, ia_S_kcld_pu, iajb_S_kcld_pu = self.compute_all_dets(self.overlap_pu[alpha])

            if self.parameters['method'] == 'CISD':
                # dt_kc/dF < d0/dR | kc >
                I_0S += 2 * oe.contract('kc,kc->', t1_dF, S_kc_pu) * S_pu * N_np * N

                # t_ia dt_kc/dF < dia/dR | kc >
                I_SS += 2 * oe.contract('ia,kc,iakc->', t1_conj, t1_dF, ia_S_kc_pu) * S_pu * N_np * N
                I_SS += 2 * oe.contract('ia,ia->', t1_conj, ia_S_pu) * oe.contract('kc,kc->', t1_dF, S_kc_pu) * N_np * N

                # t_ia dt_klcd/dF < dia/dR | klcd >
                I_SD += 0.5 * oe.contract('ia,klcd,iakcld->', t1_conj, t2_dF - np.swapaxes(t2_dF, 2, 3), ia_S_kcld_pu) * S_pu * N_np * N
                I_SD += 0.5 * oe.contract('ia,ia->', t1_conj, ia_S_pu) * oe.contract('klcd,kcld->', t2_dF - np.swapaxes(t2_dF, 2, 3), S_kcld_pu) * N_np * N
                I_SD += 2 * oe.contract('ia,klcd,iakc,ld->', t1_conj, t2_dF, ia_S_kc_pu, S_kc_pu) * N_np * N

                # t_ijab dt_kc/dF < dijab/dR | kc >
                I_DS += 0.5 * oe.contract('ijab,kc,iajbkc->', t2_conj - np.swapaxes(t2_conj, 2, 3), t1_dF, iajb_S_kc_pu) * S_pu * N_np * N
                I_DS += 0.5 * oe.contract('ijab,iajb->', t2_conj - np.swapaxes(t2_conj, 2, 3), iajb_S_pu) * oe.contract('kc,kc->', t1_dF, S_kc_pu) * N_np * N
                I_DS += 2 * oe.contract('ijab,kc,iakc,jb->', t2_conj, t1_dF, ia_S_kc_pu, ia_S_pu) * N_np * N

            # dt_ijab/dF < d0/dR | klcd >
            I_0D += 0.5 * oe.contract('klcd,kcld->', t2_dF - np.swapaxes(t2_dF, 2, 3), S_kcld_pu) * S_pu * N_np * N
            I_0D += oe.contract('ld,ld->', oe.contract('klcd,kc->ld', t2_dF, S_kc_pu), S_kc_pu) * N_np * N

            # t_ijab dt_klcd/dF < dijab/dR | klcd >
            I_DD += 0.125 * oe.contract('ijab,klcd,iajbkcld->', t2_conj - np.swapaxes(t2_conj, 2, 3), t2_dF - np.swapaxes(t2_dF, 2, 3), iajb_S_kcld_pu) * S_pu * N_np * N
            I_DD += 0.125 * oe.contract('ijab,iajb->', t2_conj - np.swapaxes(t2_conj, 2, 3), iajb_S_pu) * oe.contract('klcd,kcld->', t2_dF - np.swapaxes(t2_dF, 2, 3), S_kcld_pu) * N_np * N
            I_DD += 0.125 * 4 * oe.contract('ijab,klcd,iajbkc,ld->', t2_conj - np.swapaxes(t2_conj, 2, 3), t2_dF, iajb_S_kc_pu, S_kc_pu) * N_np * N
            I_DD += 0.125 * 2 * oe.contract('ijab,klcd,iakcld,jb->', t2_conj, t2_dF - np.swapaxes(t2_dF, 2, 3), ia_S_kcld_pu, ia_S_pu) * N_np * N
            I_DD += 0.125 * 2 * oe.contract('ijab,klcd,ia,jbkcld->', t2_conj, t2_dF - np.swapaxes(t2_dF, 2, 3), ia_S_pu, ia_S_kcld_pu) * N_np * N
            I_DD += 0.125 * 2 * 4 * oe.contract('ijab,klcd,iakc,jbld->', t2_conj, t2_dF, ia_S_kc_pu, ia_S_kc_pu) * N_np * N
            del S_pu; del ia_S_pu; del S_kc_pu; del iajb_S_pu; del S_kcld_pu; del ia_S_kc_pu; del iajb_S_kc_pu; del ia_S_kcld_pu; del iajb_S_kcld_pu
            gc.collect()

            # Negative / Unperturbed
            S_nu, ia_S_nu, S_kc_nu, iajb_S_nu, S_kcld_nu, ia_S_kc_nu, iajb_S_kc_nu, ia_S_kcld_nu, iajb_S_kcld_nu = self.compute_all_dets(self.overlap_nu[alpha])

            if self.parameters['method'] == 'CISD':
                # dt_kc/dF < d0/dR | kc >
                I_0S -= 2 * oe.contract('kc,kc->', t1_dF, S_kc_nu) * S_nu * N_nn * N

                # t_ia dt_kc/dF < dia/dR | kc >
                I_SS -= 2 * oe.contract('ia,kc,iakc->', t1_conj, t1_dF, ia_S_kc_nu) * S_nu * N_nn * N
                I_SS -= 2 * oe.contract('ia,ia->', t1_conj, ia_S_nu) * oe.contract('kc,kc->', t1_dF, S_kc_nu) * N_nn * N

                # t_ia dt_klcd/dF < dia/dR | klcd >
                I_SD -= 0.5 * oe.contract('ia,klcd,iakcld->', t1_conj, t2_dF - np.swapaxes(t2_dF, 2, 3), ia_S_kcld_nu) * S_nu * N_nn * N
                I_SD -= 0.5 * oe.contract('ia,ia->', t1_conj, ia_S_nu) * oe.contract('klcd,kcld->', t2_dF - np.swapaxes(t2_dF, 2, 3), S_kcld_nu) * N_nn * N
                I_SD -= 2 * oe.contract('ia,klcd,iakc,ld->', t1_conj, t2_dF, ia_S_kc_nu, S_kc_nu) * N_nn * N

                # t_ijab dt_kc/dF < dijab/dR | kc >
                I_DS -= 0.5 * oe.contract('ijab,kc,iajbkc->', t2_conj - np.swapaxes(t2_conj, 2, 3), t1_dF, iajb_S_kc_nu) * S_nu * N_nn * N
                I_DS -= 0.5 * oe.contract('ijab,iajb->', t2_conj - np.swapaxes(t2_conj, 2, 3), iajb_S_nu) * oe.contract('kc,kc->', t1_dF, S_kc_nu) * N_nn * N
                I_DS -= 2 * oe.contract('ijab,kc,iakc,jb->', t2_conj, t1_dF, ia_S_kc_nu, ia_S_nu) * N_nn * N

            # dt_ijab/dF < d0/dR | klcd >
            I_0D -= 0.5 * oe.contract('klcd,kcld->', t2_dF - np.swapaxes(t2_dF, 2, 3), S_kcld_nu) * S_nu * N_nn * N
            I_0D -= oe.contract('ld,ld->', oe.contract('klcd,kc->ld', t2_dF, S_kc_nu), S_kc_nu) * N_nn * N

            # t_ijab dt_klcd/dF < dijab/dR | klcd >
            I_DD -= 0.125 * oe.contract('ijab,klcd,iajbkcld->', t2_conj - np.swapaxes(t2_conj, 2, 3), t2_dF - np.swapaxes(t2_dF, 2, 3), iajb_S_kcld_nu) * S_nu * N_nn * N
            I_DD -= 0.125 * oe.contract('ijab,iajb->', t2_conj - np.swapaxes(t2_conj, 2, 3), iajb_S_nu) * oe.contract('klcd,kcld->', t2_dF - np.swapaxes(t2_dF, 2, 3), S_kcld_nu) * N_nn * N
            I_DD -= 0.125 * 4 * oe.contract('ijab,klcd,iajbkc,ld->', t2_conj - np.swapaxes(t2_conj, 2, 3), t2_dF, iajb_S_kc_nu, S_kc_nu) * N_nn * N
            I_DD -= 0.125 * 2 * oe.contract('ijab,klcd,iakcld,jb->', t2_conj, t2_dF - np.swapaxes(t2_dF, 2, 3), ia_S_kcld_nu, ia_S_nu) * N_nn * N
            I_DD -= 0.125 * 2 * oe.contract('ijab,klcd,ia,jbkcld->', t2_conj, t2_dF - np.swapaxes(t2_dF, 2, 3), ia_S_nu, ia_S_kcld_nu) * N_nn * N
            I_DD -= 0.125 * 2 * 4 * oe.contract('ijab,klcd,iakc,jbld->', t2_conj, t2_dF, ia_S_kc_nu, ia_S_kc_nu) * N_nn * N
            del S_nu; del ia_S_nu; del S_kc_nu; del iajb_S_nu; del S_kcld_nu; del ia_S_kc_nu; del iajb_S_kc_nu; del ia_S_kcld_nu; del iajb_S_kcld_nu
            gc.collect()

            # Positive / Positive
            S_pp, ia_S_pp, S_kc_pp, iajb_S_pp, S_kcld_pp, ia_S_kc_pp, iajb_S_kc_pp, ia_S_kcld_pp, iajb_S_kcld_pp = self.compute_all_dets(self.overlap_pp[alpha][beta])

            if self.parameters['method'] == 'CISD':
                # t_kc < d0/dR | dkc/dF >
                I_0S += 2 * oe.contract('kc,kc->', t1, S_kc_pp) * S_pp * N_np * N_mp

                # t_ia < dia/dR | d0/dF >
                I_S0 += 2 * oe.contract('ia,ia->', t1_conj, ia_S_pp) * S_pp * N_np * N_mp

                # t_ia t_kc < dia/dR | dkc/dF >
                I_SS += 2 * oe.contract('ia,kc,iakc->', t1_conj, t1, ia_S_kc_pp) * S_pp * N_np * N_mp
                I_SS += 2 * oe.contract('ia,ia->', t1_conj, ia_S_pp) * oe.contract('kc,kc->', t1, S_kc_pp) * N_np * N_mp

                # t_ia t_klcd < dia/dR | dklcd/dF >
                I_SD += 0.5 * oe.contract('ia,klcd,iakcld->', t1_conj, t2 - np.swapaxes(t2, 2, 3), ia_S_kcld_pp) * S_pp * N_np * N_mp
                I_SD += 0.5 * oe.contract('ia,ia->', t1_conj, ia_S_pp) * oe.contract('klcd,kcld->', t2 - np.swapaxes(t2, 2, 3), S_kcld_pp) * N_np * N_mp
                I_SD += 2 * oe.contract('ia,klcd,iakc,ld->', t1_conj, t2, ia_S_kc_pp, S_kc_pp) * N_np * N_mp

                # t_ijab t_kc < dijab/dR | dkc/dF >
                I_DS += 0.5 * oe.contract('ijab,kc,iajbkc->', t2_conj - np.swapaxes(t2_conj, 2, 3), t1, iajb_S_kc_pp) * S_pp * N_np * N_mp
                I_DS += 0.5 * oe.contract('ijab,iajb->', t2_conj - np.swapaxes(t2_conj, 2, 3), iajb_S_pp) * oe.contract('kc,kc->', t1, S_kc_pp) * N_np * N_mp
                I_DS += 2 * oe.contract('ijab,kc,iakc,jb->', t2_conj, t1, ia_S_kc_pp, ia_S_pp) * N_np * N_mp

            # t_klcd < d0/dR | dklcd/dF >
            I_0D += 0.5 * oe.contract('klcd,kcld->', t2 - np.swapaxes(t2, 2, 3), S_kcld_pp) * S_pp * N_np * N_mp
            I_0D += oe.contract('ld,ld->', oe.contract('klcd,kc->ld', t2, S_kc_pp), S_kc_pp) * N_np * N_mp

            # t_ijab < dijab/dR | d0/dF >
            I_D0 += 0.5 * oe.contract('ijab,iajb->', t2_conj - np.swapaxes(t2_conj, 2, 3), iajb_S_pp) * S_pp * N_np * N_mp
            I_D0 += oe.contract('jb,jb->', oe.contract('ijab,ia->jb', t2_conj, ia_S_pp), ia_S_pp) * N_np * N_mp

            # t_ijab t_klcd < dijab/dR | dklcd/dF >
            I_DD += 0.125 * oe.contract('ijab,klcd,iajbkcld->', t2_conj - np.swapaxes(t2_conj, 2, 3), t2 - np.swapaxes(t2, 2, 3), iajb_S_kcld_pp) * S_pp * N_np * N_mp
            I_DD += 0.125 * oe.contract('ijab,iajb->', t2_conj - np.swapaxes(t2_conj, 2, 3), iajb_S_pp) * oe.contract('klcd,kcld->', t2 - np.swapaxes(t2, 2, 3), S_kcld_pp) * N_np * N_mp
            I_DD += 0.125 * 4 * oe.contract('ijab,klcd,iajbkc,ld->', t2_conj - np.swapaxes(t2_conj, 2, 3), t2, iajb_S_kc_pp, S_kc_pp) * N_np * N_mp
            I_DD += 0.125 * 2 * oe.contract('ijab,klcd,iakcld,jb->', t2_conj, t2 - np.swapaxes(t2, 2, 3), ia_S_kcld_pp, ia_S_pp) * N_np * N_mp
            I_DD += 0.125 * 2 * oe.contract('ijab,klcd,ia,jbkcld->', t2_conj, t2 - np.swapaxes(t2, 2, 3), ia_S_pp, ia_S_kcld_pp) * N_np * N_mp
            I_DD += 0.125 * 2 * 4 * oe.contract('ijab,klcd,iakc,jbld->', t2_conj, t2, ia_S_kc_pp, ia_S_kc_pp) * N_np * N_mp
            del S_pp; del ia_S_pp; del S_kc_pp; del iajb_S_pp; del S_kcld_pp; del ia_S_kc_pp; del iajb_S_kc_pp; del ia_S_kcld_pp; del iajb_S_kcld_pp
            gc.collect()

            # Positive / Negative
            S_pn, ia_S_pn, S_kc_pn, iajb_S_pn, S_kcld_pn, ia_S_kc_pn, iajb_S_kc_pn, ia_S_kcld_pn, iajb_S_kcld_pn = self.compute_all_dets(self.overlap_pn[alpha][beta])

            if self.parameters['method'] == 'CISD':
                # t_kc < d0/dR | dkc/dF >
                I_0S -= 2 * oe.contract('kc,kc->', t1, S_kc_pn) * S_pn * N_np * N_mn

                # t_ia < dia/dR | d0/dF >
                I_S0 -= 2 * oe.contract('ia,ia->', t1_conj, ia_S_pn) * S_pn * N_np * N_mn

                # t_ia t_kc < dia/dR | dkc/dF >
                I_SS -= 2 * oe.contract('ia,kc,iakc->', t1_conj, t1, ia_S_kc_pn) * S_pn * N_np * N_mn
                I_SS -= 2 * oe.contract('ia,ia->', t1_conj, ia_S_pn) * oe.contract('kc,kc->', t1, S_kc_pn) * N_np * N_mn

                # t_ia t_klcd < dia/dR | dklcd/dF >
                I_SD -= 0.5 * oe.contract('ia,klcd,iakcld->', t1_conj, t2 - np.swapaxes(t2, 2, 3), ia_S_kcld_pn) * S_pn * N_np * N_mn
                I_SD -= 0.5 * oe.contract('ia,ia->', t1_conj, ia_S_pn) * oe.contract('klcd,kcld->', t2 - np.swapaxes(t2, 2, 3), S_kcld_pn) * N_np * N_mn
                I_SD -= 2 * oe.contract('ia,klcd,iakc,ld->', t1_conj, t2, ia_S_kc_pn, S_kc_pn) * N_np * N_mn

                # t_ijab t_kc < dijab/dR | dkc/dF >
                I_DS -= 0.5 * oe.contract('ijab,kc,iajbkc->', t2_conj - np.swapaxes(t2_conj, 2, 3), t1, iajb_S_kc_pn) * S_pn * N_np * N_mn
                I_DS -= 0.5 * oe.contract('ijab,iajb->', t2_conj - np.swapaxes(t2_conj, 2, 3), iajb_S_pn) * oe.contract('kc,kc->', t1, S_kc_pn) * N_np * N_mn
                I_DS -= 2 * oe.contract('ijab,kc,iakc,jb->', t2_conj, t1, ia_S_kc_pn, ia_S_pn) * N_np * N_mn

            # t_klcd < d0/dR | dklcd/dF >
            I_0D -= 0.5 * oe.contract('klcd,kcld->', t2 - np.swapaxes(t2, 2, 3), S_kcld_pn) * S_pn * N_np * N_mn
            I_0D -= oe.contract('ld,ld->', oe.contract('klcd,kc->ld', t2, S_kc_pn), S_kc_pn) * N_np * N_mn

            # t_ijab < dijab/dR | d0/dF >
            I_D0 -= 0.5 * oe.contract('ijab,iajb->', t2_conj - np.swapaxes(t2_conj, 2, 3), iajb_S_pn) * S_pn * N_np * N_mn
            I_D0 -= oe.contract('jb,jb->', oe.contract('ijab,ia->jb', t2_conj, ia_S_pn), ia_S_pn) * N_np * N_mn

            # t_ijab t_klcd < dijab/dR | dklcd/dF >
            I_DD -= 0.125 * oe.contract('ijab,klcd,iajbkcld->', t2_conj - np.swapaxes(t2_conj, 2, 3), t2 - np.swapaxes(t2, 2, 3), iajb_S_kcld_pn) * S_pn * N_np * N_mn
            I_DD -= 0.125 * oe.contract('ijab,iajb->', t2_conj - np.swapaxes(t2_conj, 2, 3), iajb_S_pn) * oe.contract('klcd,kcld->', t2 - np.swapaxes(t2, 2, 3), S_kcld_pn) * N_np * N_mn
            I_DD -= 0.125 * 4 * oe.contract('ijab,klcd,iajbkc,ld->', t2_conj - np.swapaxes(t2_conj, 2, 3), t2, iajb_S_kc_pn, S_kc_pn) * N_np * N_mn
            I_DD -= 0.125 * 2 * oe.contract('ijab,klcd,iakcld,jb->', t2_conj, t2 - np.swapaxes(t2, 2, 3), ia_S_kcld_pn, ia_S_pn) * N_np * N_mn
            I_DD -= 0.125 * 2 * oe.contract('ijab,klcd,ia,jbkcld->', t2_conj, t2 - np.swapaxes(t2, 2, 3), ia_S_pn, ia_S_kcld_pn) * N_np * N_mn
            I_DD -= 0.125 * 2 * 4 * oe.contract('ijab,klcd,iakc,jbld->', t2_conj, t2, ia_S_kc_pn, ia_S_kc_pn) * N_np * N_mn
            del S_pn; del ia_S_pn; del S_kc_pn; del iajb_S_pn; del S_kcld_pn; del ia_S_kc_pn; del iajb_S_kc_pn; del ia_S_kcld_pn; del iajb_S_kcld_pn
            gc.collect()

            # Negative / Positive
            S_np, ia_S_np, S_kc_np, iajb_S_np, S_kcld_np, ia_S_kc_np, iajb_S_kc_np, ia_S_kcld_np, iajb_S_kcld_np = self.compute_all_dets(self.overlap_np[alpha][beta])

            if self.parameters['method'] == 'CISD':
                # t_kc < d0/dR | dkc/dF >
                I_0S -= 2 * oe.contract('kc,kc->', t1, S_kc_np) * S_np * N_nn * N_mp

                # t_ia < dia/dR | d0/dF >
                I_S0 -= 2 * oe.contract('ia,ia->', t1_conj, ia_S_np) * S_np * N_nn * N_mp

                # t_ia t_kc < dia/dR | dkc/dF >
                I_SS -= 2 * oe.contract('ia,kc,iakc->', t1_conj, t1, ia_S_kc_np) * S_np * N_nn * N_mp
                I_SS -= 2 * oe.contract('ia,ia->', t1_conj, ia_S_np) * oe.contract('kc,kc->', t1, S_kc_np) * N_nn * N_mp

                # t_ia t_klcd < dia/dR | dklcd/dF >
                I_SD -= 0.5 * oe.contract('ia,klcd,iakcld->', t1_conj, t2 - np.swapaxes(t2, 2, 3), ia_S_kcld_np) * S_np * N_nn * N_mp
                I_SD -= 0.5 * oe.contract('ia,ia->', t1_conj, ia_S_np) * oe.contract('klcd,kcld->', t2 - np.swapaxes(t2, 2, 3), S_kcld_np) * N_nn * N_mp
                I_SD -= 2 * oe.contract('ia,klcd,iakc,ld->', t1_conj, t2, ia_S_kc_np, S_kc_np) * N_nn * N_mp

                # t_ijab t_kc < dijab/dR | dkc/dF >
                I_DS -= 0.5 * oe.contract('ijab,kc,iajbkc->', t2_conj - np.swapaxes(t2_conj, 2, 3), t1, iajb_S_kc_np) * S_np * N_nn * N_mp
                I_DS -= 0.5 * oe.contract('ijab,iajb->', t2_conj - np.swapaxes(t2_conj, 2, 3), iajb_S_np) * oe.contract('kc,kc->', t1, S_kc_np) * N_nn * N_mp
                I_DS -= 2 * oe.contract('ijab,kc,iakc,jb->', t2_conj, t1, ia_S_kc_np, ia_S_np) * N_nn * N_mp

            # t_klcd < d0/dR | dklcd/dF >
            I_0D -= 0.5 * oe.contract('klcd,kcld->', t2 - np.swapaxes(t2, 2, 3), S_kcld_np) * S_np * N_nn * N_mp
            I_0D -= oe.contract('ld,ld->', oe.contract('klcd,kc->ld', t2, S_kc_np), S_kc_np) * N_nn * N_mp

            # t_ijab < dijab/dR | d0/dF >
            I_D0 -= 0.5 * oe.contract('ijab,iajb->', t2_conj - np.swapaxes(t2_conj, 2, 3), iajb_S_np) * S_np * N_nn * N_mp
            I_D0 -= oe.contract('jb,jb->', oe.contract('ijab,ia->jb', t2_conj, ia_S_np), ia_S_np) * N_nn * N_mp

            # t_ijab t_klcd < dijab/dR | dklcd/dF >
            I_DD -= 0.125 * oe.contract('ijab,klcd,iajbkcld->', t2_conj - np.swapaxes(t2_conj, 2, 3), t2 - np.swapaxes(t2, 2, 3), iajb_S_kcld_np) * S_np * N_nn * N_mp
            I_DD -= 0.125 * oe.contract('ijab,iajb->', t2_conj - np.swapaxes(t2_conj, 2, 3), iajb_S_np) * oe.contract('klcd,kcld->', t2 - np.swapaxes(t2, 2, 3), S_kcld_np) * N_nn * N_mp
            I_DD -= 0.125 * 4 * oe.contract('ijab,klcd,iajbkc,ld->', t2_conj - np.swapaxes(t2_conj, 2, 3), t2, iajb_S_kc_np, S_kc_np) * N_nn * N_mp
            I_DD -= 0.125 * 2 * oe.contract('ijab,klcd,iakcld,jb->', t2_conj, t2 - np.swapaxes(t2, 2, 3), ia_S_kcld_np, ia_S_np) * N_nn * N_mp
            I_DD -= 0.125 * 2 * oe.contract('ijab,klcd,ia,jbkcld->', t2_conj, t2 - np.swapaxes(t2, 2, 3), ia_S_np, ia_S_kcld_np) * N_nn * N_mp
            I_DD -= 0.125 * 2 * 4 * oe.contract('ijab,klcd,iakc,jbld->', t2_conj, t2, ia_S_kc_np, ia_S_kc_np) * N_nn * N_mp
            del S_np; del ia_S_np; del S_kc_np; del iajb_S_np; del S_kcld_np; del ia_S_kc_np; del iajb_S_kc_np; del ia_S_kcld_np; del iajb_S_kcld_np
            gc.collect()

            # Negative / Negative
            S_nn, ia_S_nn, S_kc_nn, iajb_S_nn, S_kcld_nn, ia_S_kc_nn, iajb_S_kc_nn, ia_S_kcld_nn, iajb_S_kcld_nn = self.compute_all_dets(self.overlap_nn[alpha][beta])

            if self.parameters['method'] == 'CISD':
                # t_kc < d0/dR | dkc/dF >
                I_0S += 2 * oe.contract('kc,kc->', t1, S_kc_nn) * S_nn * N_nn * N_mn

                # t_ia < dia/dR | d0/dF >
                I_S0 += 2 * oe.contract('ia,ia->', t1_conj, ia_S_nn) * S_nn * N_nn * N_mn

                # t_ia t_kc < dia/dR | dkc/dF >
                I_SS += 2 * oe.contract('ia,kc,iakc->', t1_conj, t1, ia_S_kc_nn) * S_nn * N_nn * N_mn
                I_SS += 2 * oe.contract('ia,ia->', t1_conj, ia_S_nn) * oe.contract('kc,kc->', t1, S_kc_nn) * N_nn * N_mn

                # t_ia t_klcd < dia/dR | dklcd/dF >
                I_SD += 0.5 * oe.contract('ia,klcd,iakcld->', t1_conj, t2 - np.swapaxes(t2, 2, 3), ia_S_kcld_nn) * S_nn * N_nn * N_mn
                I_SD += 0.5 * oe.contract('ia,ia->', t1_conj, ia_S_nn) * oe.contract('klcd,kcld->', t2 - np.swapaxes(t2, 2, 3), S_kcld_nn) * N_nn * N_mn
                I_SD += 2 * oe.contract('ia,klcd,iakc,ld->', t1_conj, t2, ia_S_kc_nn, S_kc_nn) * N_nn * N_mn

                # t_ijab t_kc < dijab/dR | dkc/dF >
                I_DS += 0.5 * oe.contract('ijab,kc,iajbkc->', t2_conj - np.swapaxes(t2_conj, 2, 3), t1, iajb_S_kc_nn) * S_nn * N_nn * N_mn
                I_DS += 0.5 * oe.contract('ijab,iajb->', t2_conj - np.swapaxes(t2_conj, 2, 3), iajb_S_nn) * oe.contract('kc,kc->', t1, S_kc_nn) * N_nn * N_mn
                I_DS += 2 * oe.contract('ijab,kc,iakc,jb->', t2_conj, t1, ia_S_kc_nn, ia_S_nn) * N_nn * N_mn

            # t_klcd < d0/dR | dklcd/dF >
            I_0D += 0.5 * oe.contract('klcd,kcld->', t2 - np.swapaxes(t2, 2, 3), S_kcld_nn) * S_nn * N_nn * N_mn
            I_0D += oe.contract('ld,ld->', oe.contract('klcd,kc->ld', t2, S_kc_nn), S_kc_nn) * N_nn * N_mn

            # t_ijab < dijab/dR | d0/dF >
            I_D0 += 0.5 * oe.contract('ijab,iajb->', t2_conj - np.swapaxes(t2_conj, 2, 3), iajb_S_nn) * S_nn * N_nn * N_mn
            I_D0 += oe.contract('jb,jb->', oe.contract('ijab,ia->jb', t2_conj, ia_S_nn), ia_S_nn) * N_nn * N_mn

            # t_ijab t_klcd < dijab/dR | dklcd/dF >
            I_DD += 0.125 * oe.contract('ijab,klcd,iajbkcld->', t2_conj - np.swapaxes(t2_conj, 2, 3), t2 - np.swapaxes(t2, 2, 3), iajb_S_kcld_nn) * S_nn * N_nn * N_mn
            I_DD += 0.125 * oe.contract('ijab,iajb->', t2_conj - np.swapaxes(t2_conj, 2, 3), iajb_S_nn) * oe.contract('klcd,kcld->', t2 - np.swapaxes(t2, 2, 3), S_kcld_nn) * N_nn * N_mn
            I_DD += 0.125 * 4 * oe.contract('ijab,klcd,iajbkc,ld->', t2_conj - np.swapaxes(t2_conj, 2, 3), t2, iajb_S_kc_nn, S_kc_nn) * N_nn * N_mn
            I_DD += 0.125 * 2 * oe.contract('ijab,klcd,iakcld,jb->', t2_conj, t2 - np.swapaxes(t2, 2, 3), ia_S_kcld_nn, ia_S_nn) * N_nn * N_mn
            I_DD += 0.125 * 2 * oe.contract('ijab,klcd,ia,jbkcld->', t2_conj, t2 - np.swapaxes(t2, 2, 3), ia_S_nn, ia_S_kcld_nn) * N_nn * N_mn
            I_DD += 0.125 * 2 * 4 * oe.contract('ijab,klcd,iakc,jbld->', t2_conj, t2, ia_S_kc_nn, ia_S_kc_nn) * N_nn * N_mn
            del S_nn; del ia_S_nn; del S_kc_nn; del iajb_S_nn; del S_kcld_nn; del ia_S_kc_nn; del iajb_S_kc_nn; del ia_S_kcld_nn; del iajb_S_kcld_nn
            gc.collect()

        I = I_00 + I_0D + I_D0 + I_DD + I_0S + I_S0 + I_SS + I_SD + I_DS
        

        t1 = time.time()
        print(f"{self.perturbation.name} element computed in {t1-t0} seconds.")

        return self.finite_difference_factor * I.imag



    def convert_SO_coefficients(self, overlap, bra_T_list, ket_T_list):
        """ Compute determinant coefficients in a biorthonormal basis using the LU factorization. """
        # Setting up occupied and virtual spaces.
        nf = 2 * self.nfzc
        no = 2 * self.ndocc
        nv = 2 * self.nbf - 2 * self.ndocc
        nt = 2 * self.nbf

        # Obtain overlap and amplitudes.
        S = np.copy(overlap)

        # Perform LU factorization.
        L, U = lu_factorization(S)

        # Obtain amplitudes.
        number_type = np.result_type(L, U, *bra_T_list[:3], *ket_T_list[:3])
        T0_bra = np.array(bra_T_list[0], dtype=number_type)
        T1_bra = np.array(bra_T_list[1], dtype=number_type)
        T2_bra = np.array(bra_T_list[2], dtype=number_type)

        T0_ket = np.array(ket_T_list[0], dtype=number_type)
        T1_ket = np.array(ket_T_list[1], dtype=number_type)
        T2_ket = np.array(ket_T_list[2], dtype=number_type)

        # Setting up arrays for MP2 and CID with empty singles, and for RHF with empty singles and doubles.
        if np.ndim(T1_bra) == 0:
            T1_bra = np.zeros((no-nf,nv), dtype=number_type)
        if np.ndim(T1_ket) == 0:
            T1_ket = np.zeros((no-nf,nv), dtype=number_type)
        if np.ndim(T2_bra) == 0:
            T2_bra = np.zeros((no-nf,no-nf,nv,nv), dtype=number_type)
        if np.ndim(T2_ket) == 0:
            T2_ket = np.zeros((no-nf,no-nf,nv,nv), dtype=number_type)

        # Update coefficients one orbital at a time.
        # Amplitude rows exclude the frozen core, so occupied spin orbital q is row q - nf. Core orbitals are never holes,
        # so their steps (q < nf) only scale by U[q,q], and holes never move into them.
        for q in range(0,nt):
            if q < no:
                # Singles update.
                for i in range(0,no-nf):
                    if i + nf == q:
                        for s in range(nf,q):
                            # (not of K')
                            T1_ket[i,:] -= U[s,q] * T1_ket[s-nf,:]
                            T1_bra[i,:] -= L[q,s] * T1_bra[s-nf,:]

                # Doubles update.
                for i in range(0,no-nf):
                    for j in range(0,no-nf):
                        if i + nf == q:
                            for s in range(nf,q):
                                # (not of K')
                                T2_ket[i,j,:,:] -= U[s,q] * T2_ket[s-nf,j,:,:]
                                T2_bra[i,j,:,:] -= L[q,s] * T2_bra[s-nf,j,:,:]
                        if j + nf == q:
                            for s in range(nf,q):
                                # (not of K')
                                T2_ket[i,j,:,:] -= U[s,q] * T2_ket[i,s-nf,:,:]
                                T2_bra[i,j,:,:] -= L[q,s] * T2_bra[i,s-nf,:,:]

            elif q >= no:
                Q = q - no
                # Reference update (not of K').
                for s in range(nf,no):
                        T0_ket += U[s,q] * T1_ket[s-nf,Q]
                        T0_bra += L[q,s] * T1_bra[s-nf,Q]

                # Singles update.
                for a in range(0,nv):
                    if a != Q:
                        for s in range(0,q):
                            S = s - no
                            if nf <= s < no:
                                # (not of K' with q vir and s occ)
                                T1_ket[:,a] += U[s,q] * T2_ket[:,s-nf,a,Q]     # Excluding factor of 4 in notes since T2 carries prefactor of 1/4.
                                T1_bra[:,a] += L[q,s] * T2_bra[:,s-nf,a,Q]     # Excluding factor of 4 in notes since T2 carries prefactor of 1/4.
                            if a == S:
                                # (not of K' with q vir and s vir)
                                T1_ket[:,a] += U[s,q] * T1_ket[:,Q]
                                T1_bra[:,a] += L[q,s] * T1_bra[:,Q]
                    elif a == Q:
                        # (of K')
                        T1_ket[:,a] *= U[q,q]
                        T1_bra[:,a] *= L[q,q]

                # Doubles update.
                for a in range(0,nv):
                    for b in range(0,nv):
                        if a == Q or b == Q:
                            # (of K')
                            T2_ket[:,:,a,b] *= U[q,q]
                            T2_bra[:,:,a,b] *= L[q,q]
                        if a != Q and b != Q:
                            for s in range(0,q):
                                S = s - no
                                if a == S:
                                    # (not of K')
                                    T2_ket[:,:,a,b] += U[s,q] * T2_ket[:,:,Q,b]
                                    T2_bra[:,:,a,b] += L[q,s] * T2_bra[:,:,Q,b]
                                if b == S:
                                    T2_ket[:,:,a,b] += U[s,q] * T2_ket[:,:,a,Q]
                                    T2_bra[:,:,a,b] += L[q,s] * T2_bra[:,:,a,Q]

            # Updates for q of K' in the occupied space such that the previous updates were done on the q-1 step.
            if q < no:
                # Reference update (of K').
                T0_ket *= U[q,q]
                T0_bra *= L[q,q]

                # Singles update.
                for i in range(0,no-nf):
                    if i + nf != q:
                        # (of K')
                        T1_ket[i,:] *= U[q,q]
                        T1_bra[i,:] *= L[q,q]

                # Doubles update.
                for i in range(0,no-nf):
                    for j in range(0,no-nf):
                        if i + nf != q and j + nf != q:
                            # (of K')
                            T2_ket[i,j,:,:] *= U[q,q]
                            T2_bra[i,j,:,:] *= L[q,q]

        bra_T_list_lu = [T0_bra, T1_bra, T2_bra]
        ket_T_list_lu = [T0_ket, T1_ket, T2_ket]

        return bra_T_list_lu, ket_T_list_lu



    def spin_orbital_overlap(self, overlap):
        """Return an MO overlap matrix in the spin-orbital basis.

        Parameters
        ----------
        overlap : ndarray
            Bra/ket MO overlap, spatial (nbf x nbf) or spin-orbital (2 nbf x 2 nbf).

        Returns
        -------
        ndarray
            The overlap in spin orbitals, ordered 1a, 1b, 2a, 2b, ...

        Notes
        -----
        The _SO methods store spin-orbital overlaps. RHF has no _SO method, so it stores spatial overlaps and they are
        written in spin orbitals here without changing the stored ones. A correlated spatial method (e.g. 'CISD') has
        spatial amplitudes the spin-orbital route cannot read, so it raises rather than returning a wrong number.
        """
        if overlap.shape[0] == 2 * self.nbf:
            return overlap
        if self.parameters['method'] != 'RHF':
            raise ValueError(f"The spin-orbital route needs spin-orbital amplitudes; method '{self.parameters['method']}' is spatial (use the _SO method or the spatial route).")
        return compute_so_overlap(self.nbf, overlap)



    def compute_SO_element_LU(self, alpha, beta, normalization='full'):
        """Compute the electronic part of one tensor element (alpha, beta) in the spin-orbital basis
        using a biorthonormal representation of the perturbed orbitals
        obtained by and LU factorization.

        Sums all determinant contributions (HF, singles, doubles) appropriate
        for the method specified in ``parameters['method']``.

        Parameters
        ----------
        alpha : int
            Nuclear displacement index (0 to 3*natom - 1).
        beta : int
            Field direction index (0, 1, or 2).
        normalization : {'full', 'intermediate'}, optional
            Wavefunction normalization convention (default ``'full'``).

        Returns
        -------
        float
            overlap_prefactor / (4 h_R h_F) times the imaginary part of the central-difference overlap sum.
        """
        t0 = time.time()
        # Setting up normalization factors.
        N, N_np, N_nn, N_mp, N_mn = self.compute_normalization(alpha, beta, normalization)

        # Setting up t-amplitude derivatives.
        dT_dR = []
        dT_dF = []
        T_bra = []
        T_ket = []

        for x in range(3):
            dT_dR.append(np.conjugate(self.nuc_pos_T[alpha][x] - self.nuc_neg_T[alpha][x]))
            dT_dF.append(self.field_pos_T[beta][x] - self.field_neg_T[beta][x])
            T_bra.append(np.conjugate(self.unperturbed_T[x]))
            T_ket.append(self.unperturbed_T[x])

        # Setting up arrays for MP2 and CID with empty singles.
        nf = 2 * self.nfzc
        no = 2 * self.ndocc
        nv = 2 * self.nbf - 2 * self.ndocc

        if np.ndim(dT_dR[1]) == 0:
            dT_dR[1] = np.zeros((no-nf,nv))
        if np.ndim(dT_dF[1]) == 0:
            dT_dF[1] = np.zeros((no-nf,nv))

        # Move the perturbation from the overlap matrix to the determinant coefficients by LU decomposition.
        T_nump_bra, T_nump_ket = self.convert_SO_coefficients(self.spin_orbital_overlap(self.overlap_up[beta]), dT_dR, T_ket)
        T_numn_bra, T_numn_ket = self.convert_SO_coefficients(self.spin_orbital_overlap(self.overlap_un[beta]), dT_dR, T_ket)

        T_npmu_bra, T_npmu_ket = self.convert_SO_coefficients(self.spin_orbital_overlap(self.overlap_pu[alpha]), T_bra, dT_dF)
        T_nnmu_bra, T_nnmu_ket = self.convert_SO_coefficients(self.spin_orbital_overlap(self.overlap_nu[alpha]), T_bra, dT_dF)

        T_npmp_bra, T_npmp_ket = self.convert_SO_coefficients(self.spin_orbital_overlap(self.overlap_pp[alpha][beta]), T_bra, T_ket)
        T_npmn_bra, T_npmn_ket = self.convert_SO_coefficients(self.spin_orbital_overlap(self.overlap_pn[alpha][beta]), T_bra, T_ket)
        T_nnmp_bra, T_nnmp_ket = self.convert_SO_coefficients(self.spin_orbital_overlap(self.overlap_np[alpha][beta]), T_bra, T_ket)
        T_nnmn_bra, T_nnmn_ket = self.convert_SO_coefficients(self.spin_orbital_overlap(self.overlap_nn[alpha][beta]), T_bra, T_ket)

        # Compute the HF term.
        I_00 = dT_dR[0] * dT_dF[0] * N * N
        I_00 += T_nump_bra[0] * T_nump_ket[0] * N * N_mp - T_numn_bra[0] * T_numn_ket[0] * N * N_mn
        I_00 += T_npmu_bra[0] * T_npmu_ket[0] * N_np * N - T_nnmu_bra[0] * T_nnmu_ket[0] * N_nn * N
        I_00 += T_npmp_bra[0] * T_npmp_ket[0] * N_np * N_mp - T_npmn_bra[0] * T_npmn_ket[0] * N_np * N_mn - T_nnmp_bra[0] * T_nnmp_ket[0] * N_nn * N_mp + T_nnmn_bra[0] * T_nnmn_ket[0] * N_nn * N_mn

        if self.parameters['method'] != 'RHF':
            # Add singles contribution (for all methods).
            I_SS =  oe.contract('ia,ia->', dT_dR[1], dT_dF[1]) * N * N
            I_SS += oe.contract('ia,ia->', T_nump_bra[1], T_nump_ket[1]) * N * N_mp - oe.contract('ia,ia->', T_numn_bra[1], T_numn_ket[1]) * N * N_mn 
            I_SS += oe.contract('ia,ia->', T_npmu_bra[1], T_npmu_ket[1]) * N_np * N - oe.contract('ia,ia->', T_nnmu_bra[1], T_nnmu_ket[1]) * N_nn * N
            I_SS += oe.contract('ia,ia->', T_npmp_bra[1], T_npmp_ket[1]) * N_np * N_mp - oe.contract('ia,ia->', T_npmn_bra[1], T_npmn_ket[1]) * N_np * N_mn - oe.contract('ia,ia->', T_nnmp_bra[1], T_nnmp_ket[1]) * N_nn * N_mp + oe.contract('ia,ia->', T_nnmn_bra[1], T_nnmn_ket[1]) * N_nn * N_mn

            # Add doubles contribution (for all methods).
            I_DD =  0.25 * (oe.contract('ijab,ijab->', dT_dR[2], dT_dF[2]) * N * N)
            I_DD += 0.25 * (oe.contract('ijab,ijab->', T_nump_bra[2], T_nump_ket[2]) * N * N_mp - oe.contract('ijab,ijab->', T_numn_bra[2], T_numn_ket[2]) * N * N_mn)
            I_DD += 0.25 * (oe.contract('ijab,ijab->', T_npmu_bra[2], T_npmu_ket[2]) * N_np * N - oe.contract('ijab,ijab->', T_nnmu_bra[2], T_nnmu_ket[2]) * N_nn * N)
            I_DD += 0.25 * (oe.contract('ijab,ijab->', T_npmp_bra[2], T_npmp_ket[2]) * N_np * N_mp - oe.contract('ijab,ijab->', T_npmn_bra[2], T_npmn_ket[2]) * N_np * N_mn - oe.contract('ijab,ijab->', T_nnmp_bra[2], T_nnmp_ket[2]) * N_nn * N_mp + oe.contract('ijab,ijab->', T_nnmn_bra[2], T_nnmn_ket[2]) * N_nn * N_mn)
        else:
            I_SS = 0
            I_DD = 0

        I = I_00 + I_DD + I_SS

        t1 =time.time()
        print(f"{self.perturbation.name} element computed in {t1-t0} seconds by LU decomposition.")

        return self.finite_difference_factor * I.imag



    def compute_spatial_normalization(self, alpha, beta, normalization):
        """Compute spatial-orbital wavefunction normalization factors for the given displacement pair."""
        # The spatial overlap of a closed-shell wavefunction with itself is c0^2 + 2 sum |t_ia|^2 + 2 sum |t_ijab|^2 - sum t_ijab* t_ijba.
        def inverse_norm(T, singles):
            norm = T[0]**2 + 2 * oe.contract('ijab,ijab->', np.conjugate(T[2]), T[2]) - oe.contract('ijab,ijba->', np.conjugate(T[2]), T[2])
            if singles:
                norm += 2 * oe.contract('ia,ia->', np.conjugate(T[1]), T[1])
            return 1 / np.sqrt(norm)

        if self.parameters['method'] == 'RHF' or normalization == 'intermediate':
            return 1, 1, 1, 1, 1

        singles = self.parameters['method'] == 'CISD'
        N = inverse_norm(self.unperturbed_T, singles)
        N_np = inverse_norm(self.nuc_pos_T[alpha], singles)
        N_nn = inverse_norm(self.nuc_neg_T[alpha], singles)
        N_mp = inverse_norm(self.field_pos_T[beta], singles)
        N_mn = inverse_norm(self.field_neg_T[beta], singles)

        return N, N_np, N_nn, N_mp, N_mn



    def convert_spatial_coefficients(self, overlap, bra_T_list, ket_T_list):
        """ Compute spatial determinant coefficients in a biorthonormal basis using the LU factorization. """
        # Setting up occupied and virtual spaces.
        nf = self.nfzc
        no = self.ndocc
        nv = self.nbf - self.ndocc
        nt = self.nbf

        # Obtain overlap and amplitudes.
        S = np.copy(overlap)

        # Perform LU factorization. The spin-orbital factors are the spatial ones on each spin block (Eq. SA_LU).
        L, U = lu_factorization(S)

        # Obtain amplitudes.
        number_type = np.result_type(L, U, *bra_T_list[:3], *ket_T_list[:3])
        T0_bra = np.array(bra_T_list[0], dtype=number_type)
        T1_bra = np.array(bra_T_list[1], dtype=number_type)
        T2_bra = np.array(bra_T_list[2], dtype=number_type)

        T0_ket = np.array(ket_T_list[0], dtype=number_type)
        T1_ket = np.array(ket_T_list[1], dtype=number_type)
        T2_ket = np.array(ket_T_list[2], dtype=number_type)

        # Setting up arrays for MP2 and CID with empty singles, and for RHF with empty singles and doubles.
        if np.ndim(T1_bra) == 0:
            T1_bra = np.zeros((no-nf,nv), dtype=number_type)
        if np.ndim(T1_ket) == 0:
            T1_ket = np.zeros((no-nf,nv), dtype=number_type)
        if np.ndim(T2_bra) == 0:
            T2_bra = np.zeros((no-nf,no-nf,nv,nv), dtype=number_type)
        if np.ndim(T2_ket) == 0:
            T2_ket = np.zeros((no-nf,no-nf,nv,nv), dtype=number_type)

        # Update coefficients one spatial orbital at a time, each step replacing q_alpha then q_beta.
        # T1 is d~_i^a and T2 is 4 d~_ij^ab in the notes, so the notes' 4 d~ becomes T2, 8 d~ becomes 2 T2, and
        # the 4 d~ d~ products become T2. Every right-hand side uses the step q-1 coefficients (the _old copies).
        # Amplitude rows exclude the frozen core, so occupied spatial orbital q is row q - nf. Core orbitals are never
        # holes, so their steps (q < nf) only scale by U[q,q]^2, and holes never move into them.
        for q in range(0,nt):
            T0_ket_old = np.copy(T0_ket)
            T1_ket_old = np.copy(T1_ket)
            T2_ket_old = np.copy(T2_ket)
            T0_bra_old = np.copy(T0_bra)
            T1_bra_old = np.copy(T1_bra)
            T2_bra_old = np.copy(T2_bra)

            if q < no:
                # Reference update, q_alpha and q_beta of K' (Eq. SA_BetaScaleOcc_a).
                T0_ket = U[q,q]**2 * T0_ket_old
                T0_bra = L[q,q]**2 * T0_bra_old

                # Singles update.
                for i in range(0,no-nf):
                    if i + nf != q:
                        # (q_alpha and q_beta of K', Eq. SA_BetaScaleOccSingles_a)
                        T1_ket[i,:] = U[q,q]**2 * T1_ket_old[i,:]
                        T1_bra[i,:] = L[q,q]**2 * T1_bra_old[i,:]
                    elif i + nf == q:
                        # (q_alpha not of K', q_beta of K', Eq. SA_BetaScaleOccSingles_b)
                        T1_ket[i,:] = T1_ket_old[i,:]
                        T1_bra[i,:] = T1_bra_old[i,:]
                        for s in range(nf,q):
                            T1_ket[i,:] -= U[s,q] * T1_ket_old[s-nf,:]
                            T1_bra[i,:] -= L[q,s] * T1_bra_old[s-nf,:]
                        T1_ket[i,:] *= U[q,q]
                        T1_bra[i,:] *= L[q,q]

                # Doubles update.
                for i in range(0,no-nf):
                    for j in range(0,no-nf):
                        if i + nf != q and j + nf != q:
                            # (q_alpha and q_beta of K', Eq. SA_BetaScaleOccAB_a)
                            T2_ket[i,j,:,:] = U[q,q]**2 * T2_ket_old[i,j,:,:]
                            T2_bra[i,j,:,:] = L[q,q]**2 * T2_bra_old[i,j,:,:]
                        elif i + nf == q and j + nf != q:
                            # (q_alpha not of K', q_beta of K', Eq. SA_BetaScaleOccAB_b)
                            T2_ket[i,j,:,:] = T2_ket_old[i,j,:,:]
                            T2_bra[i,j,:,:] = T2_bra_old[i,j,:,:]
                            for s in range(nf,q):
                                T2_ket[i,j,:,:] -= U[s,q] * T2_ket_old[s-nf,j,:,:]
                                T2_bra[i,j,:,:] -= L[q,s] * T2_bra_old[s-nf,j,:,:]
                            T2_ket[i,j,:,:] *= U[q,q]
                            T2_bra[i,j,:,:] *= L[q,q]
                        elif i + nf != q and j + nf == q:
                            # (q_alpha of K', q_beta not of K', Eq. SA_BetaAB_a)
                            T2_ket[i,j,:,:] = T2_ket_old[i,j,:,:]
                            T2_bra[i,j,:,:] = T2_bra_old[i,j,:,:]
                            for s in range(nf,q):
                                T2_ket[i,j,:,:] -= U[s,q] * T2_ket_old[i,s-nf,:,:]
                                T2_bra[i,j,:,:] -= L[q,s] * T2_bra_old[i,s-nf,:,:]
                            T2_ket[i,j,:,:] *= U[q,q]
                            T2_bra[i,j,:,:] *= L[q,q]
                        elif i + nf == q and j + nf == q:
                            # (q_alpha and q_beta not of K', Eq. SA_BetaAB_b)
                            T2_ket[i,j,:,:] = T2_ket_old[i,j,:,:]
                            T2_bra[i,j,:,:] = T2_bra_old[i,j,:,:]
                            for s in range(nf,q):
                                T2_ket[i,j,:,:] -= U[s,q] * T2_ket_old[s-nf,j,:,:]
                                T2_bra[i,j,:,:] -= L[q,s] * T2_bra_old[s-nf,j,:,:]
                                T2_ket[i,j,:,:] -= U[s,q] * T2_ket_old[i,s-nf,:,:]
                                T2_bra[i,j,:,:] -= L[q,s] * T2_bra_old[i,s-nf,:,:]
                                for s_prime in range(nf,q):
                                    T2_ket[i,j,:,:] += U[s,q] * U[s_prime,q] * T2_ket_old[s_prime-nf,s-nf,:,:]
                                    T2_bra[i,j,:,:] += L[q,s] * L[q,s_prime] * T2_bra_old[s_prime-nf,s-nf,:,:]

            elif q >= no:
                Q = q - no
                # Reference update, q_alpha and q_beta not of K' (Eq. SA_BetaRef_a).
                for s in range(nf,no):
                    T0_ket += 2 * U[s,q] * T1_ket_old[s-nf,Q]
                    T0_bra += 2 * L[q,s] * T1_bra_old[s-nf,Q]
                    for s_prime in range(nf,no):
                        T0_ket += U[s,q] * U[s_prime,q] * T2_ket_old[s_prime-nf,s-nf,Q,Q]
                        T0_bra += L[q,s] * L[q,s_prime] * T2_bra_old[s_prime-nf,s-nf,Q,Q]

                # Singles update.
                for a in range(0,nv):
                    if a == Q:
                        # (q_alpha of K', q_beta not of K', Eq. SA_BetaA_a)
                        for s in range(nf,no):
                            T1_ket[:,a] += U[s,q] * T2_ket_old[:,s-nf,Q,Q]
                            T1_bra[:,a] += L[q,s] * T2_bra_old[:,s-nf,Q,Q]
                        T1_ket[:,a] *= U[q,q]
                        T1_bra[:,a] *= L[q,q]
                    elif a != Q:
                        # (q_alpha and q_beta not of K', Eq. SA_BetaA_b)
                        for s in range(0,q):
                            A = no + a
                            if nf <= s < no:
                                # (s occ)
                                T1_ket[:,a] += U[s,q] * (2 * T2_ket_old[:,s-nf,a,Q] - T2_ket_old[:,s-nf,Q,a])
                                T1_bra[:,a] += L[q,s] * (2 * T2_bra_old[:,s-nf,a,Q] - T2_bra_old[:,s-nf,Q,a])
                                if A < q:
                                    # (s occ and s' = a vir)
                                    T1_ket[:,a] += U[s,q] * U[A,q] * T2_ket_old[:,s-nf,Q,Q]
                                    T1_bra[:,a] += L[q,s] * L[q,A] * T2_bra_old[:,s-nf,Q,Q]
                            if s == A:
                                # (s vir)
                                T1_ket[:,a] += U[s,q] * T1_ket_old[:,Q]
                                T1_bra[:,a] += L[q,s] * T1_bra_old[:,Q]

                # Doubles update.
                for a in range(0,nv):
                    for b in range(0,nv):
                        A = no + a
                        B = no + b
                        if a == Q and b == Q:
                            # (q_alpha and q_beta of K', Eq. SA_BetaScaleVirDoubles_a)
                            T2_ket[:,:,a,b] = U[q,q]**2 * T2_ket_old[:,:,a,b]
                            T2_bra[:,:,a,b] = L[q,q]**2 * T2_bra_old[:,:,a,b]
                        elif a == Q and b != Q:
                            # (q_alpha of K', q_beta not of K', Eq. SA_BetaAB_a)
                            if B < q:
                                T2_ket[:,:,a,b] += U[B,q] * T2_ket_old[:,:,Q,Q]
                                T2_bra[:,:,a,b] += L[q,B] * T2_bra_old[:,:,Q,Q]
                            T2_ket[:,:,a,b] *= U[q,q]
                            T2_bra[:,:,a,b] *= L[q,q]
                        elif a != Q and b == Q:
                            # (q_alpha not of K', q_beta of K', Eq. SA_BetaScaleVirDoubles_b)
                            if A < q:
                                T2_ket[:,:,a,b] += U[A,q] * T2_ket_old[:,:,Q,Q]
                                T2_bra[:,:,a,b] += L[q,A] * T2_bra_old[:,:,Q,Q]
                            T2_ket[:,:,a,b] *= U[q,q]
                            T2_bra[:,:,a,b] *= L[q,q]
                        elif a != Q and b != Q:
                            # (q_alpha and q_beta not of K', Eq. SA_BetaAB_b)
                            if A < q:
                                T2_ket[:,:,a,b] += U[A,q] * T2_ket_old[:,:,Q,b]
                                T2_bra[:,:,a,b] += L[q,A] * T2_bra_old[:,:,Q,b]
                            if B < q:
                                T2_ket[:,:,a,b] += U[B,q] * T2_ket_old[:,:,a,Q]
                                T2_bra[:,:,a,b] += L[q,B] * T2_bra_old[:,:,a,Q]
                            if A < q and B < q:
                                T2_ket[:,:,a,b] += U[A,q] * U[B,q] * T2_ket_old[:,:,Q,Q]
                                T2_bra[:,:,a,b] += L[q,A] * L[q,B] * T2_bra_old[:,:,Q,Q]

        bra_T_list_lu = [T0_bra, T1_bra, T2_bra]
        ket_T_list_lu = [T0_ket, T1_ket, T2_ket]

        return bra_T_list_lu, ket_T_list_lu



    def contract_spatial_doubles(self, bra_T2, ket_T2):
        """Contract closed-shell doubles coefficients as 2 sum c_ijab d_ijab - sum c_ijab d_ijba."""
        return 2 * oe.contract('ijab,ijab->', bra_T2, ket_T2) - oe.contract('ijab,ijba->', bra_T2, ket_T2)



    def compute_spatial_element_LU(self, alpha, beta, normalization='full'):
        """Compute the electronic part of one tensor element (alpha, beta) in the spatial orbital basis
        using a biorthonormal representation of the perturbed orbitals
        obtained by an LU factorization.

        Sums all determinant contributions (HF, singles, doubles) appropriate
        for the method specified in ``parameters['method']``.

        Parameters
        ----------
        alpha : int
            Nuclear displacement index (0 to 3*natom - 1).
        beta : int
            Field direction index (0, 1, or 2).
        normalization : {'full', 'intermediate'}, optional
            Wavefunction normalization convention (default ``'full'``).

        Returns
        -------
        float
            overlap_prefactor / (4 h_R h_F) times the imaginary part of the central-difference overlap sum.
        """
        t0 = time.time()
        # Setting up normalization factors.
        N, N_np, N_nn, N_mp, N_mn = self.compute_spatial_normalization(alpha, beta, normalization)

        # Setting up t-amplitude derivatives.
        dT_dR = []
        dT_dF = []
        T_bra = []
        T_ket = []

        for x in range(3):
            dT_dR.append(np.conjugate(self.nuc_pos_T[alpha][x] - self.nuc_neg_T[alpha][x]))
            dT_dF.append(self.field_pos_T[beta][x] - self.field_neg_T[beta][x])
            T_bra.append(np.conjugate(self.unperturbed_T[x]))
            T_ket.append(self.unperturbed_T[x])

        # Setting up arrays for MP2 and CID with empty singles.
        nf = self.nfzc
        no = self.ndocc
        nv = self.nbf - self.ndocc

        if np.ndim(dT_dR[1]) == 0:
            dT_dR[1] = np.zeros((no-nf,nv))
        if np.ndim(dT_dF[1]) == 0:
            dT_dF[1] = np.zeros((no-nf,nv))

        # Move the perturbation from the overlap matrix to the determinant coefficients by LU decomposition.
        T_nump_bra, T_nump_ket = self.convert_spatial_coefficients(self.overlap_up[beta], dT_dR, T_ket)
        T_numn_bra, T_numn_ket = self.convert_spatial_coefficients(self.overlap_un[beta], dT_dR, T_ket)

        T_npmu_bra, T_npmu_ket = self.convert_spatial_coefficients(self.overlap_pu[alpha], T_bra, dT_dF)
        T_nnmu_bra, T_nnmu_ket = self.convert_spatial_coefficients(self.overlap_nu[alpha], T_bra, dT_dF)

        T_npmp_bra, T_npmp_ket = self.convert_spatial_coefficients(self.overlap_pp[alpha][beta], T_bra, T_ket)
        T_npmn_bra, T_npmn_ket = self.convert_spatial_coefficients(self.overlap_pn[alpha][beta], T_bra, T_ket)
        T_nnmp_bra, T_nnmp_ket = self.convert_spatial_coefficients(self.overlap_np[alpha][beta], T_bra, T_ket)
        T_nnmn_bra, T_nnmn_ket = self.convert_spatial_coefficients(self.overlap_nn[alpha][beta], T_bra, T_ket)

        # Compute the HF term.
        I_00 = dT_dR[0] * dT_dF[0] * N * N
        I_00 += T_nump_bra[0] * T_nump_ket[0] * N * N_mp - T_numn_bra[0] * T_numn_ket[0] * N * N_mn
        I_00 += T_npmu_bra[0] * T_npmu_ket[0] * N_np * N - T_nnmu_bra[0] * T_nnmu_ket[0] * N_nn * N
        I_00 += T_npmp_bra[0] * T_npmp_ket[0] * N_np * N_mp - T_npmn_bra[0] * T_npmn_ket[0] * N_np * N_mn - T_nnmp_bra[0] * T_nnmp_ket[0] * N_nn * N_mp + T_nnmn_bra[0] * T_nnmn_ket[0] * N_nn * N_mn

        if self.parameters['method'] != 'RHF':
            # Add singles contribution (for all methods). The factor of 2 sums the alpha and beta singles.
            I_SS =  2 * oe.contract('ia,ia->', dT_dR[1], dT_dF[1]) * N * N
            I_SS += 2 * (oe.contract('ia,ia->', T_nump_bra[1], T_nump_ket[1]) * N * N_mp - oe.contract('ia,ia->', T_numn_bra[1], T_numn_ket[1]) * N * N_mn)
            I_SS += 2 * (oe.contract('ia,ia->', T_npmu_bra[1], T_npmu_ket[1]) * N_np * N - oe.contract('ia,ia->', T_nnmu_bra[1], T_nnmu_ket[1]) * N_nn * N)
            I_SS += 2 * (oe.contract('ia,ia->', T_npmp_bra[1], T_npmp_ket[1]) * N_np * N_mp - oe.contract('ia,ia->', T_npmn_bra[1], T_npmn_ket[1]) * N_np * N_mn - oe.contract('ia,ia->', T_nnmp_bra[1], T_nnmp_ket[1]) * N_nn * N_mp + oe.contract('ia,ia->', T_nnmn_bra[1], T_nnmn_ket[1]) * N_nn * N_mn)

            # Add doubles contribution (for all methods). The alpha-beta, alpha-alpha, and beta-beta blocks sum to 2 ijab,ijab - ijab,ijba.
            I_DD =  self.contract_spatial_doubles(dT_dR[2], dT_dF[2]) * N * N
            I_DD += self.contract_spatial_doubles(T_nump_bra[2], T_nump_ket[2]) * N * N_mp - self.contract_spatial_doubles(T_numn_bra[2], T_numn_ket[2]) * N * N_mn
            I_DD += self.contract_spatial_doubles(T_npmu_bra[2], T_npmu_ket[2]) * N_np * N - self.contract_spatial_doubles(T_nnmu_bra[2], T_nnmu_ket[2]) * N_nn * N
            I_DD += self.contract_spatial_doubles(T_npmp_bra[2], T_npmp_ket[2]) * N_np * N_mp - self.contract_spatial_doubles(T_npmn_bra[2], T_npmn_ket[2]) * N_np * N_mn - self.contract_spatial_doubles(T_nnmp_bra[2], T_nnmp_ket[2]) * N_nn * N_mp + self.contract_spatial_doubles(T_nnmn_bra[2], T_nnmn_ket[2]) * N_nn * N_mn
        else:
            I_SS = 0
            I_DD = 0

        I = I_00 + I_DD + I_SS

        t1 = time.time()
        print(f"{self.perturbation.name} element computed in {t1-t0} seconds by LU decomposition.")

        return self.finite_difference_factor * I.imag



    def compute_nuclear_term(self):
        """Return the nuclear part of the tensor, shape (3 * natom, 3), from perturbation.compute_nuclear_term."""
        # Positions measured from the gauge origin the electronic part was computed about (no effect on the VG APT).
        return self.perturbation.compute_nuclear_term(self.geom - self.gauge_origin, self.Z)



    def compute_tensor(self, route='spatial', normalization='full'):
        """Compute the whole tensor, electronic and nuclear parts separately.

        Parameters
        ----------
        route : {'spatial', 'SO', 'spatial_LU', 'SO_LU'}, optional
            Which per-element routine computes the electronic part (default 'spatial').
        normalization : {'full', 'intermediate'}, optional
            Wavefunction normalization convention (default 'full').

        Returns
        -------
        electronic : ndarray, shape (3 * natom, 3)
            Electronic part.
        nuclear : ndarray, shape (3 * natom, 3)
            Nuclear part. The full tensor is electronic + nuclear.
        """
        routes = {'spatial': self.compute_spatial_element, 'SO': self.compute_SO_element,
                  'spatial_LU': self.compute_spatial_element_LU, 'SO_LU': self.compute_SO_element_LU}
        if route not in routes:
            raise ValueError(f"Unknown route '{route}'; choose from {sorted(routes)}.")
        n = 3 * len(self.Z)
        electronic = np.array([[np.real(routes[route](lambd_alpha, beta, normalization=normalization))
                                for beta in range(3)] for lambd_alpha in range(n)])
        return electronic, self.compute_nuclear_term()
