"""This script contains a set of functions for analytic evaluation of the atomic axial tensors."""

import numpy as np
import psi4
import gc
import opt_einsum as oe
from apyib.analytic_base import AnalyticDerivative
from apyib.perturbations import ORBITAL_RESPONSE
from apyib.mp2_wfn import mp2_wfn
from apyib.ci_wfn import ci_wfn
from apyib.utils import solve_general_DIIS


class analytic_derivative(AnalyticDerivative):
    """Analytic atomic axial tensors for RHF, MP2, CID, and CISD wavefunctions."""



    def compute_RHF_AATs(self, orbitals='non-canonical'):
        """Compute analytic RHF atomic axial tensors.

        Parameters
        ----------
        orbitals : {'non-canonical', 'canonical'}, optional
            Orbital convention (default ``'non-canonical'``).

        Returns
        -------
        AAT_HF : ndarray, shape (3*natom, 3)
            Hartree-Fock contribution to the AAT ``dI_beta / dR_alpha`` [a.u.].
        """
        m = self._setup_mo_basis()
        v_ = m.v_
        o = m.o
        natom, atoms = m.natom, m.atoms

        kernel_R = self._build_cphf_kernel(m, ORBITAL_RESPONSE['geom'])
        F_alpha_nuc, S_nuc, half_S = [], [], []
        for atom in atoms:
            skeleton = self._skeleton_derivatives(m, 'geom', atom=atom)
            F_alpha_nuc.extend(skeleton.F)
            S_nuc.extend(skeleton.S)
            half_S.extend(skeleton.half_S)
        U_R = self._solve_cphf(m, kernel_R, F_alpha_nuc, S_nuc, orbitals)

        kernel_H = self._build_cphf_kernel(m, ORBITAL_RESPONSE['F_mag'])
        U_H = self._solve_cphf(m, kernel_H, self._skeleton_derivatives(m, 'F_mag').F, orbitals=orbitals)

        AAT_HF = np.zeros((natom * 3, 3))
        for lambda_alpha in range(3 * natom):
            for beta in range(3):
                AAT_HF[lambda_alpha][beta] += 2 * oe.contract("em,em", U_H[beta][v_, o],
                                                               U_R[lambda_alpha][v_, o]
                                                               + half_S[lambda_alpha][o, v_].T)

        return AAT_HF



    def compute_MP2_AATs(self, normalization='full', orbitals='non-canonical', print_level=0):
        """Compute analytic MP2 atomic axial tensors.

        Parameters
        ----------
        normalization : {'full', 'intermediate'}, optional
            Wavefunction normalization convention (default ``'full'``).
        orbitals : {'non-canonical', 'canonical'}, optional
            Orbital convention (default ``'non-canonical'``).
        print_level : int, optional
            Verbosity level; 0 (default) suppresses diagnostic output.

        Returns
        -------
        ndarray, shape (3*natom, 3)
            MP2 AAT ``dI_beta / dR_alpha`` [a.u.].
        """
        wfn_MP2 = mp2_wfn(self.parameters, self.wfn)
        E_MP2, t2 = wfn_MP2.solve_MP2()

        m = self._setup_mo_basis()
        o_, v_ = m.o_, m.v_
        o = m.o
        natom, atoms = m.natom, m.atoms

        AAT_HF = np.zeros((natom * 3, 3))
        AAT_1 = np.zeros((natom * 3, 3))
        AAT_2 = np.zeros((natom * 3, 3))
        AAT_3 = np.zeros((natom * 3, 3))
        AAT_4 = np.zeros((natom * 3, 3))
        AAT_Norm = np.zeros((natom * 3, 3))

        if normalization == 'intermediate':
            N = 1
        elif normalization == 'full':
            N = 1 / np.sqrt(1 + oe.contract('ijab,ijab', t2, 2 * t2 - t2.swapaxes(2, 3)))

        # ------------------------------------------------------------------ #
        # Magnetic CPHF: vectorized over 3 field directions.                 #
        # ------------------------------------------------------------------ #
        kernel_H = self._build_cphf_kernel(m, ORBITAL_RESPONSE['F_mag'])
        skeleton_H = self._skeleton_derivatives(m, 'F_mag')
        U_H = self._solve_cphf(m, kernel_H, skeleton_H.F, orbitals=orbitals)

        # Post-CPHF magnetic processing: df_dH, dERI_dH, dt2_dH per direction.
        dT2_dH = []
        for b in range(3):
            df_dH = self._fock_derivative(m, kernel_H, U_H[b], skeleton_H.F[b])
            dERI_dH = self._eri_derivative(m, kernel_H, U_H[b])

            # Derivative of the MP2 T2 amplitudes: differentiated integrals plus
            # Fock-derivative terms, divided by the MP2 energy denominator.
            dt2_dH = dERI_dH.copy().swapaxes(0, 2).swapaxes(1, 3)[o_, o_, v_, v_]
            dt2_dH += oe.contract('ac,ijcb->ijab', df_dH[v_, v_], t2)
            dt2_dH += oe.contract('bc,ijac->ijab', df_dH[v_, v_], t2)
            dt2_dH -= oe.contract('ki,kjab->ijab', df_dH[o_, o_], t2)
            dt2_dH -= oe.contract('kj,ikab->ijab', df_dH[o_, o_], t2)
            dt2_dH /= wfn_MP2.D_ijab

            dT2_dH.append(dt2_dH)
            if print_level > 0:
                print("\nMagnetic Field Perturbation Data:")
                print("Cartesian: ", b)
                print("Maximum dt2/dH: ", np.max(dt2_dH))

        # ------------------------------------------------------------------ #
        # Nuclear CPHF: vectorized over all 3*natom displacements.           #
        # ------------------------------------------------------------------ #
        kernel_R = self._build_cphf_kernel(m, ORBITAL_RESPONSE['geom'])

        # Post-CPHF nuclear processing: df_dR, dERI_dR, dt2_dR, AAT contractions. Solved one atom at a time, so the
        # skeleton two-electron derivatives of only one atom are held.
        for N1 in atoms:
            skeleton_R = self._skeleton_derivatives(m, 'geom', atom=N1)
            U_R_atom = self._solve_cphf(m, kernel_R, skeleton_R.F, skeleton_R.S, orbitals)
            for a in range(3):
                U_R = U_R_atom[a]
                half_S_core_a = skeleton_R.half_S[a]
                lambda_alpha = 3 * N1 + a

                df_dR = self._fock_derivative(m, kernel_R, U_R, skeleton_R.F[a], skeleton_R.S[a])
                dERI_dR = self._eri_derivative(m, kernel_R, U_R, skeleton_R.ERI[a])

                # Derivative of the MP2 T2 amplitudes w.r.t. nuclear displacement.
                dt2_dR = dERI_dR.copy()[o_, o_, v_, v_]
                dt2_dR -= oe.contract('kjab,ik->ijab', t2, df_dR[o_, o_])
                dt2_dR -= oe.contract('ikab,kj->ijab', t2, df_dR[o_, o_])
                dt2_dR += oe.contract('ijcb,ac->ijab', t2, df_dR[v_, v_])
                dt2_dR += oe.contract('ijac,cb->ijab', t2, df_dR[v_, v_])
                dt2_dR /= wfn_MP2.D_ijab

                if print_level > 0:
                    print("\nNuclear Perturbation Data:")
                    print("Atom: ", N1)
                    print("Cartesian: ", a)
                    print("Maximum dt2/dR: ", np.max(dt2_dR))

                # Derivative of the full-normalization factor w.r.t. this displacement.
                N_R = -(1 / np.sqrt((1 + oe.contract('ijab,ijab', np.conjugate(t2), 2 * t2 - t2.swapaxes(2, 3)))**3))
                N_R *= 0.5 * (oe.contract('ijab,ijab', np.conjugate(dt2_dR), 2 * t2 - t2.swapaxes(2, 3))
                              + oe.contract('ijab,ijab', dt2_dR, np.conjugate(2 * t2 - t2.swapaxes(2, 3))))

                # AAT components, summed at the end: AAT_HF (reference/reference),
                # AAT_1-4 (doubles/doubles), AAT_Norm (normalization-derivative
                # correction, full normalization only). The canonical and
                # non-canonical branches differ in the within-block U treatment.
                for beta in range(3):
                    if orbitals == 'canonical':
                        AAT_HF[lambda_alpha][beta] += N**2 * 2 * oe.contract("em,em", U_H[beta][v_, o], U_R[v_, o] + half_S_core_a[o, v_].T)

                        AAT_1[lambda_alpha][beta] += N**2 * oe.contract("ijab,ijab", 2 * dt2_dR - dt2_dR.swapaxes(2, 3), dT2_dH[beta])

                        AAT_2[lambda_alpha][beta] -= N**2 * 2.0 * oe.contract("ijab,kjab,ki", 2 * dt2_dR - dt2_dR.swapaxes(2, 3), t2, U_H[beta][o_, o_])
                        AAT_2[lambda_alpha][beta] += N**2 * 2.0 * oe.contract("ijab,ijcb,ac", 2 * dt2_dR - dt2_dR.swapaxes(2, 3), t2, U_H[beta][v_, v_])

                        AAT_3[lambda_alpha][beta] -= N**2 * 2.0 * oe.contract("klcd,mlcd,mk", 2 * dT2_dH[beta] - dT2_dH[beta].swapaxes(2, 3), t2, U_R[o_, o_] + half_S_core_a[o_, o_].T)
                        AAT_3[lambda_alpha][beta] += N**2 * 2.0 * oe.contract("klcd,kled,ce", 2 * dT2_dH[beta] - dT2_dH[beta].swapaxes(2, 3), t2, U_R[v_, v_] + half_S_core_a[v_, v_].T)

                        AAT_4[lambda_alpha][beta] += N**2 * 2.0 * oe.contract("ijab,kjab,km,im", t2, 2 * t2 - t2.swapaxes(2, 3), U_H[beta][o_, o], U_R[o_, o] + half_S_core_a[o, o_].T)
                        AAT_4[lambda_alpha][beta] += N**2 * 2.0 * oe.contract("ijab,ijcb,ec,ea", t2, 2 * t2 - t2.swapaxes(2, 3), U_H[beta][v_, v_], U_R[v_, v_] + half_S_core_a[v_, v_].T)
                        AAT_4[lambda_alpha][beta] += N**2 * 2.0 * oe.contract("ijab,ijab,em,em", t2, 2 * t2 - t2.swapaxes(2, 3), U_H[beta][v_, o], U_R[v_, o] + half_S_core_a[o, v_].T)
                        AAT_4[lambda_alpha][beta] -= N**2 * 2.0 * oe.contract("ijab,imab,ej,em", t2, 2 * t2 - t2.swapaxes(2, 3), U_H[beta][v_, o_], U_R[v_, o_] + half_S_core_a[o_, v_].T)
                        AAT_4[lambda_alpha][beta] -= N**2 * 2.0 * oe.contract("ijab,ijae,bm,em", t2, 2 * t2 - t2.swapaxes(2, 3), U_H[beta][v_, o], U_R[v_, o] + half_S_core_a[o, v_].T)

                        if normalization == 'full':
                            AAT_Norm[lambda_alpha][beta] -= N * N_R * 2.0 * oe.contract("ijab,kjab,ki", 2 * t2 - t2.swapaxes(2, 3), t2, U_H[beta][o_, o_])
                            AAT_Norm[lambda_alpha][beta] += N * N_R * 2.0 * oe.contract("ijab,ijcb,ac", 2 * t2 - t2.swapaxes(2, 3), t2, U_H[beta][v_, v_])
                            AAT_Norm[lambda_alpha][beta] += N * N_R * 1.0 * oe.contract("ijab,ijab", 2 * t2 - t2.swapaxes(2, 3), dT2_dH[beta])

                    if orbitals == 'non-canonical':
                        AAT_HF[lambda_alpha][beta] += N**2 * 2 * oe.contract("em,em", U_H[beta][v_, o], U_R[v_, o] + half_S_core_a[o, v_].T)

                        AAT_1[lambda_alpha][beta] += N**2 * oe.contract("ijab,ijab", 2 * dt2_dR - dt2_dR.swapaxes(2, 3), dT2_dH[beta])

                        AAT_2[lambda_alpha][beta] += 0

                        AAT_3[lambda_alpha][beta] -= N**2 * 2.0 * oe.contract("ijab,kjab,ki", 2 * dT2_dH[beta] - dT2_dH[beta].swapaxes(2, 3), t2, U_R[o_, o_] + half_S_core_a[o_, o_].T)
                        AAT_3[lambda_alpha][beta] += N**2 * 2.0 * oe.contract("ijab,ijcb,ac", 2 * dT2_dH[beta] - dT2_dH[beta].swapaxes(2, 3), t2, U_R[v_, v_] + half_S_core_a[v_, v_].T)

                        AAT_4[lambda_alpha][beta] += N**2 * 2.0 * oe.contract("ijab,kjab,km,im", t2, 2 * t2 - t2.swapaxes(2, 3), U_H[beta][o_, o], U_R[o_, o] + half_S_core_a[o, o_].T)
                        AAT_4[lambda_alpha][beta] += N**2 * 2.0 * oe.contract("ijab,ijab,em,em", t2, 2 * t2 - t2.swapaxes(2, 3), U_H[beta][v_, o], U_R[v_, o] + half_S_core_a[o, v_].T)
                        AAT_4[lambda_alpha][beta] -= N**2 * 2.0 * oe.contract("ijab,imab,ej,em", t2, 2 * t2 - t2.swapaxes(2, 3), U_H[beta][v_, o_], U_R[v_, o_] + half_S_core_a[o_, v_].T)
                        AAT_4[lambda_alpha][beta] -= N**2 * 2.0 * oe.contract("ijab,ijae,bm,em", t2, 2 * t2 - t2.swapaxes(2, 3), U_H[beta][v_, o], U_R[v_, o] + half_S_core_a[o, v_].T)

                        if normalization == 'full':
                            AAT_Norm[lambda_alpha][beta] += N * N_R * 1.0 * oe.contract("ijab,ijab", 2 * t2 - t2.swapaxes(2, 3), dT2_dH[beta])

        if print_level > 0:
            print("\nHartree-Fock AAT:")
            print(AAT_HF, "\n")
            print("Doubles/Doubles:")
            print(AAT_1 + AAT_2 + AAT_3 + AAT_4, "\n")

        return AAT_HF + AAT_1 + AAT_2 + AAT_3 + AAT_4 + AAT_Norm



    def compute_CISD_AATs(self, normalization='full', orbitals='non-canonical', print_level=0):
        """Compute analytic CISD atomic axial tensors.

        Parameters
        ----------
        normalization : {'full', 'intermediate'}, optional
            Wavefunction normalization convention (default ``'full'``).
        orbitals : {'non-canonical', 'canonical'}, optional
            Orbital convention (default ``'non-canonical'``).
        print_level : int, optional
            Verbosity level; 0 (default) suppresses output.

        Returns
        -------
        ndarray, shape (3*natom, 3)
            CISD AAT ``dI_beta / dR_alpha`` [a.u.].
        """
        # Compute T2 amplitudes and MP2 energy.
        wfn_CISD = ci_wfn(self.parameters, self.wfn)
        E_CISD, t1, t2 = wfn_CISD.solve_CISD()

        m = self._setup_mo_basis()
        o_, v_, t_ = m.o_, m.v_, m.t_
        o = m.o
        natom, atoms = m.natom, m.atoms
        ERI, F = m.ERI, m.F
        Nuc_Gradient = self.H.molecule.nuclear_repulsion_energy_deriv1().np

        # Set up the atomic axial tensor.
        AAT = np.zeros((natom * 3, 3))

        # Setting up different components of the AATs.
        # CISD AAT components labelled by bra/ket excitation level: the first
        # label is the nuclear-derivative (bra) block and the second the
        # magnetic-derivative (ket) block, with 0 = reference, S = singles,
        # D = doubles. AAT_Norm is the full-normalization derivative correction.
        AAT_HF = np.zeros((natom * 3, 3))
        AAT_S0 = np.zeros((natom * 3, 3))
        AAT_0S = np.zeros((natom * 3, 3))
        AAT_SS = np.zeros((natom * 3, 3))
        AAT_DS = np.zeros((natom * 3, 3))
        AAT_SD = np.zeros((natom * 3, 3))
        AAT_DD = np.zeros((natom * 3, 3))
        AAT_Norm = np.zeros((natom * 3, 3))

        # Compute normalization factor.
        if normalization == 'intermediate':
            N = 1
        elif normalization == 'full':
            N = 1 / np.sqrt(1 + 2*oe.contract('ia,ia', t1, t1) + oe.contract('ijab,ijab', t2, 2*t2 - t2.swapaxes(2,3)))

        # Set up derivative t-amplitude matrices.
        dT1_dH = []
        dT2_dH = []

        # Set up U-coefficient matrices for AAT calculations.
        U_H = []

        # Compute OPD and TPD matrices for use in computing the energy gradient.
        # Compute normalize amplitudes. The densities always use the full normalization, under their own name so the
        # requested N above still reaches the AAT terms.
        N_density = 1 / np.sqrt(1**2 + 2*oe.contract('ia,ia->', np.conjugate(t1), t1) + oe.contract('ijab,ijab->', np.conjugate(t2), 2*t2-t2.swapaxes(2,3)))
        t0_n = N_density.copy()
        t1_n = t1 * N_density
        t2_n = t2 * N_density

        # Build the CISD one-particle density matrix (OPD) in the MO basis from
        # the normalized reference/singles/doubles amplitudes (t0_n, t1_n, t2_n).
        D_pq = np.zeros_like(F)
        D_pq[o_,o_] -= 2 * oe.contract('ja,ia->ij', np.conjugate(t1_n), t1_n) + 2 * oe.contract('jkab,ikab->ij', np.conjugate(2*t2_n - t2_n.swapaxes(2,3)), t2_n)
        D_pq[v_,v_] += 2 * oe.contract('ia,ib->ab', np.conjugate(t1_n), t1_n) + 2 * oe.contract('ijac,ijbc->ab', np.conjugate(2*t2_n - t2_n.swapaxes(2,3)), t2_n)
        D_pq[o_,v_] += 2 * np.conjugate(t0_n) * t1_n + 2 * oe.contract('jb,ijab->ia', np.conjugate(t1_n), t2_n - t2_n.swapaxes(2,3))
        D_pq[v_,o_] += 2 * np.conjugate(t1_n.T) * t0_n + 2 * oe.contract('ijab,jb->ai', np.conjugate(t2_n - t2_n.swapaxes(2,3)), t1_n)
        D_pq = D_pq[t_,t_]

        # Build the CISD two-particle density matrix (TPD) in the MO basis.
        D_pqrs = np.zeros_like(ERI)
        D_pqrs[o_,o_,o_,o_] += oe.contract('klab,ijab->ijkl', np.conjugate(t2_n), (2*t2_n - t2_n.swapaxes(2,3)))
        D_pqrs[v_,v_,v_,v_] += oe.contract('ijab,ijcd->abcd', np.conjugate(t2_n), (2*t2_n - t2_n.swapaxes(2,3)))
        D_pqrs[o_,v_,v_,o_] += 4 * oe.contract('ja,ib->iabj', np.conjugate(t1_n), t1_n)
        D_pqrs[o_,v_,o_,v_] -= 2 * oe.contract('ja,ib->iajb', np.conjugate(t1_n), t1_n)
        D_pqrs[v_,o_,o_,v_] += 2 * oe.contract('jkac,ikbc->aijb', np.conjugate(2*t2_n - t2_n.swapaxes(2,3)), 2*t2_n - t2_n.swapaxes(2,3))

        D_pqrs[v_,o_,v_,o_] -= 4 * oe.contract('jkac,ikbc->aibj', np.conjugate(t2_n), t2_n)
        D_pqrs[v_,o_,v_,o_] += 2 * oe.contract('jkac,ikcb->aibj', np.conjugate(t2_n), t2_n)
        D_pqrs[v_,o_,v_,o_] += 2 * oe.contract('jkca,ikbc->aibj', np.conjugate(t2_n), t2_n)
        D_pqrs[v_,o_,v_,o_] -= 4 * oe.contract('jkca,ikcb->aibj', np.conjugate(t2_n), t2_n)

        D_pqrs[o_,o_,v_,v_] += np.conjugate(t0_n) * (2*t2_n -t2_n.swapaxes(2,3))
        D_pqrs[v_,v_,o_,o_] += np.conjugate(2*t2_n.swapaxes(0,2).swapaxes(1,3) - t2_n.swapaxes(2,3).swapaxes(0,2).swapaxes(1,3)) * t0_n
        D_pqrs[v_,o_,v_,v_] += 2 * oe.contract('ja,ijcb->aibc', np.conjugate(t1_n), 2*t2_n - t2_n.swapaxes(2,3))
        D_pqrs[o_,v_,o_,o_] -= 2 * oe.contract('kjab,ib->iajk', np.conjugate(2*t2_n - t2_n.swapaxes(2,3)), t1_n)
        D_pqrs[v_,v_,v_,o_] += 2 * oe.contract('jiab,jc->abci', np.conjugate(2*t2_n - t2_n.swapaxes(2,3)), t1_n)
        D_pqrs[o_,o_,o_,v_] -= 2 * oe.contract('kb,ijba->ijka', np.conjugate(t1_n), 2*t2_n - t2_n.swapaxes(2,3))
        D_pqrs = D_pqrs[t_,t_,t_,t_]

        kernel_H = self._build_cphf_kernel(m, ORBITAL_RESPONSE['F_mag'])
        skeleton_H = self._skeleton_derivatives(m, 'F_mag')
        U_H = self._solve_cphf(m, kernel_H, skeleton_H.F, orbitals=orbitals)

        # Per-direction DIIS post-processing for magnetic amplitude derivatives.
        for a in range(3):
            U_h = U_H[a]

            df_dH = self._fock_derivative(m, kernel_H, U_h, skeleton_H.F[a])
            dERI_dH = self._eri_derivative(m, kernel_H, U_h)

            # Compute CISD energy gradient.
            dE_dH = oe.contract('pq,pq->', df_dH[t_,t_], D_pq) + oe.contract('pqrs,pqrs->', dERI_dH[t_,t_,t_,t_], D_pqrs)

            # Computing the HF energy gradient.
            dE_dH_HF = 2 * oe.contract('ii->', skeleton_H.F[a][o,o])
            dE_dH_tot = dE_dH + dE_dH_HF

            # Compute dT1_dH guess amplitudes.
            dt1_dH = -dE_dH * t1
            dt1_dH -= oe.contract('ji,ja->ia', df_dH[o_,o_], t1)
            dt1_dH += oe.contract('ab,ib->ia', df_dH[v_,v_], t1)
            dt1_dH += oe.contract('jabi,jb->ia', 2.0 * dERI_dH[o_,v_,v_,o_] - dERI_dH.swapaxes(2,3)[o_,v_,v_,o_], t1)
            dt1_dH += oe.contract('jb,ijab->ia', df_dH[o_,v_], 2.0 * t2 - t2.swapaxes(2,3))
            dt1_dH += oe.contract('ajbc,ijbc->ia', 2.0 * dERI_dH[v_,o_,v_,v_] - dERI_dH.swapaxes(2,3)[v_,o_,v_,v_], t2)
            dt1_dH -= oe.contract('kjib,kjab->ia', 2.0 * dERI_dH[o_,o_,o_,v_] - dERI_dH.swapaxes(2,3)[o_,o_,o_,v_], t2)
            dt1_dH /= wfn_CISD.D_ia

            # Compute dT2_dH guess amplitudes.
            dt2_dH = -dE_dH * t2
            dt2_dH += oe.contract('abcj,ic->ijab', dERI_dH[v_,v_,v_,o_], t1)
            dt2_dH += oe.contract('abic,jc->ijab', dERI_dH[v_,v_,o_,v_], t1)
            dt2_dH -= oe.contract('kbij,ka->ijab', dERI_dH[o_,v_,o_,o_], t1)
            dt2_dH -= oe.contract('akij,kb->ijab', dERI_dH[v_,o_,o_,o_], t1)
            dt2_dH += oe.contract('ac,ijcb->ijab', df_dH[v_,v_], t2)
            dt2_dH += oe.contract('bc,ijac->ijab', df_dH[v_,v_], t2)
            dt2_dH -= oe.contract('ki,kjab->ijab', df_dH[o_,o_], t2)
            dt2_dH -= oe.contract('kj,ikab->ijab', df_dH[o_,o_], t2)
            dt2_dH += oe.contract('klij,klab->ijab', dERI_dH[o_,o_,o_,o_], t2)
            dt2_dH += oe.contract('abcd,ijcd->ijab', dERI_dH[v_,v_,v_,v_], t2)
            dt2_dH -= oe.contract('kbcj,ikca->ijab', dERI_dH[o_,v_,v_,o_], t2)
            dt2_dH += oe.contract('kaci,kjcb->ijab', 2.0 * dERI_dH[o_,v_,v_,o_] - dERI_dH.swapaxes(2,3)[o_,v_,v_,o_], t2)
            dt2_dH -= oe.contract('kbic,kjac->ijab', dERI_dH[o_,v_,o_,v_], t2)
            dt2_dH -= oe.contract('kaci,kjbc->ijab', dERI_dH[o_,v_,v_,o_], t2)
            dt2_dH += oe.contract('kbcj,ikac->ijab', 2.0 * dERI_dH[o_,v_,v_,o_] - dERI_dH.swapaxes(2,3)[o_,v_,v_,o_], t2)
            dt2_dH -= oe.contract('kajc,ikcb->ijab', dERI_dH[o_,v_,o_,v_], t2)
            dt2_dH /= wfn_CISD.D_ijab

            # Solve for initial CISD energy gradient.
            dE_dH_proj =  2.0 * oe.contract('ia,ia->', t1, df_dH[o_,v_]) + oe.contract('ijab,ijab->', t2, 2.0 * dERI_dH[o_,o_,v_,v_] - dERI_dH.swapaxes(2,3)[o_,o_,v_,v_])
            dE_dH_proj += 2.0 * oe.contract('ia,ia->', dt1_dH, F[o_,v_]) + oe.contract('ijab,ijab->', dt2_dH, 2.0 * ERI[o_,o_,v_,v_] - ERI.swapaxes(2,3)[o_,o_,v_,v_])
            dt1_dH = dt1_dH.copy()
            dt2_dH = dt2_dH.copy()

            # Start iterative procedure.
            iteration = 1
            while iteration <= self.parameters['max_iterations']:
                dE_dH_proj_old = dE_dH_proj
                dt1_dH_old = dt1_dH.copy()
                dt2_dH_old = dt2_dH.copy()

                # Solving for the derivative residuals.
                dRt1_dH = df_dH.copy().swapaxes(0,1)[o_,v_]

                dRt1_dH -= dE_dH_proj * t1
                dRt1_dH -= oe.contract('ji,ja->ia', df_dH[o_,o_], t1)
                dRt1_dH += oe.contract('ab,ib->ia', df_dH[v_,v_], t1)
                dRt1_dH += oe.contract('jabi,jb->ia', 2.0 * dERI_dH[o_,v_,v_,o_] - dERI_dH.swapaxes(2,3)[o_,v_,v_,o_], t1)
                dRt1_dH += oe.contract('jb,ijab->ia', df_dH[o_,v_], 2.0 * t2 - t2.swapaxes(2,3))
                dRt1_dH += oe.contract('ajbc,ijbc->ia', 2.0 * dERI_dH[v_,o_,v_,v_] - dERI_dH.swapaxes(2,3)[v_,o_,v_,v_], t2)
                dRt1_dH -= oe.contract('kjib,kjab->ia', 2.0 * dERI_dH[o_,o_,o_,v_] - dERI_dH.swapaxes(2,3)[o_,o_,o_,v_], t2)

                dRt1_dH -= E_CISD * dt1_dH
                dRt1_dH -= oe.contract('ji,ja->ia', F[o_,o_], dt1_dH)
                dRt1_dH += oe.contract('ab,ib->ia', F[v_,v_], dt1_dH)
                dRt1_dH += oe.contract('jabi,jb->ia', 2.0 * ERI[o_,v_,v_,o_] - ERI.swapaxes(2,3)[o_,v_,v_,o_], dt1_dH)
                dRt1_dH += oe.contract('jb,ijab->ia', F[o_,v_], 2.0 * dt2_dH - dt2_dH.swapaxes(2,3))
                dRt1_dH += oe.contract('ajbc,ijbc->ia', 2.0 * ERI[v_,o_,v_,v_] - ERI.swapaxes(2,3)[v_,o_,v_,v_], dt2_dH)
                dRt1_dH -= oe.contract('kjib,kjab->ia', 2.0 * ERI[o_,o_,o_,v_] - ERI.swapaxes(2,3)[o_,o_,o_,v_], dt2_dH)

                dRt2_dH = dERI_dH.copy().swapaxes(0,2).swapaxes(1,3)[o_,o_,v_,v_]

                dRt2_dH -= dE_dH_proj * t2
                dRt2_dH += oe.contract('abcj,ic->ijab', dERI_dH[v_,v_,v_,o_], t1)
                dRt2_dH += oe.contract('abic,jc->ijab', dERI_dH[v_,v_,o_,v_], t1)
                dRt2_dH -= oe.contract('kbij,ka->ijab', dERI_dH[o_,v_,o_,o_], t1)
                dRt2_dH -= oe.contract('akij,kb->ijab', dERI_dH[v_,o_,o_,o_], t1)
                dRt2_dH += oe.contract('ac,ijcb->ijab', df_dH[v_,v_], t2)
                dRt2_dH += oe.contract('bc,ijac->ijab', df_dH[v_,v_], t2)
                dRt2_dH -= oe.contract('ki,kjab->ijab', df_dH[o_,o_], t2)
                dRt2_dH -= oe.contract('kj,ikab->ijab', df_dH[o_,o_], t2)
                dRt2_dH += oe.contract('klij,klab->ijab', dERI_dH[o_,o_,o_,o_], t2)
                dRt2_dH += oe.contract('abcd,ijcd->ijab', dERI_dH[v_,v_,v_,v_], t2)
                dRt2_dH -= oe.contract('kbcj,ikca->ijab', dERI_dH[o_,v_,v_,o_], t2)
                dRt2_dH += oe.contract('kaci,kjcb->ijab', 2.0 * dERI_dH[o_,v_,v_,o_] - dERI_dH.swapaxes(2,3)[o_,v_,v_,o_], t2)
                dRt2_dH -= oe.contract('kbic,kjac->ijab', dERI_dH[o_,v_,o_,v_], t2)
                dRt2_dH -= oe.contract('kaci,kjbc->ijab', dERI_dH[o_,v_,v_,o_], t2)
                dRt2_dH += oe.contract('kbcj,ikac->ijab', 2.0 * dERI_dH[o_,v_,v_,o_] - dERI_dH.swapaxes(2,3)[o_,v_,v_,o_], t2)
                dRt2_dH -= oe.contract('kajc,ikcb->ijab', dERI_dH[o_,v_,o_,v_], t2)

                dRt2_dH -= E_CISD * dt2_dH
                dRt2_dH += oe.contract('abcj,ic->ijab', ERI[v_,v_,v_,o_], dt1_dH)
                dRt2_dH += oe.contract('abic,jc->ijab', ERI[v_,v_,o_,v_], dt1_dH)
                dRt2_dH -= oe.contract('kbij,ka->ijab', ERI[o_,v_,o_,o_], dt1_dH)
                dRt2_dH -= oe.contract('akij,kb->ijab', ERI[v_,o_,o_,o_], dt1_dH)
                dRt2_dH += oe.contract('ac,ijcb->ijab', F[v_,v_], dt2_dH)
                dRt2_dH += oe.contract('bc,ijac->ijab', F[v_,v_], dt2_dH)
                dRt2_dH -= oe.contract('ki,kjab->ijab', F[o_,o_], dt2_dH)
                dRt2_dH -= oe.contract('kj,ikab->ijab', F[o_,o_], dt2_dH)
                dRt2_dH += oe.contract('klij,klab->ijab', ERI[o_,o_,o_,o_], dt2_dH)
                dRt2_dH += oe.contract('abcd,ijcd->ijab', ERI[v_,v_,v_,v_], dt2_dH)
                dRt2_dH -= oe.contract('kbcj,ikca->ijab', ERI[o_,v_,v_,o_], dt2_dH)
                dRt2_dH += oe.contract('kaci,kjcb->ijab', 2.0 * ERI[o_,v_,v_,o_] - ERI.swapaxes(2,3)[o_,v_,v_,o_], dt2_dH)
                dRt2_dH -= oe.contract('kbic,kjac->ijab', ERI[o_,v_,o_,v_], dt2_dH)
                dRt2_dH -= oe.contract('kaci,kjbc->ijab', ERI[o_,v_,v_,o_], dt2_dH)
                dRt2_dH += oe.contract('kbcj,ikac->ijab', 2.0 * ERI[o_,v_,v_,o_] - ERI.swapaxes(2,3)[o_,v_,v_,o_], dt2_dH)
                dRt2_dH -= oe.contract('kajc,ikcb->ijab', ERI[o_,v_,o_,v_], dt2_dH)

                dt1_dH += dRt1_dH / wfn_CISD.D_ia
                dt2_dH += dRt2_dH / wfn_CISD.D_ijab

                # Perform DIIS extrapolation.
                if self.parameters['DIIS']:
                    occ = len(dt1_dH)
                    vir = len(dt1_dH[0])
                    dt1_dH_flat = len(np.reshape(dt1_dH, (-1)))
                    dt2_dH_flat = len(np.reshape(dt2_dH, (-1)))
                    res_vec = np.concatenate((np.reshape(dRt1_dH, (-1)), np.reshape(dRt2_dH, (-1))))
                    t_vec = np.concatenate((np.reshape(dt1_dH, (-1)), np.reshape(dt2_dH, (-1))))
                    if iteration == 1:
                        t_iter = np.atleast_2d(t_vec).T
                        e_iter = np.atleast_2d(res_vec).T
                    t_vec, e_iter, t_iter = solve_general_DIIS(self.parameters, res_vec, t_vec, e_iter, t_iter, iteration)
                    dt1_dH = np.reshape(t_vec[0:dt1_dH_flat], (occ, vir))
                    dt2_dH = np.reshape(t_vec[dt1_dH_flat:], (occ, occ, vir, vir))

                # Compute new CISD energy gradient.
                dE_dH_proj =  2.0 * oe.contract('ia,ia->', t1, df_dH[o_,v_]) + oe.contract('ijab,ijab->', t2, 2.0 * dERI_dH[o_,o_,v_,v_] - dERI_dH.swapaxes(2,3)[o_,o_,v_,v_])
                dE_dH_proj += 2.0 * oe.contract('ia,ia->', dt1_dH, F[o_,v_]) + oe.contract('ijab,ijab->', dt2_dH, 2.0 * ERI[o_,o_,v_,v_] - ERI.swapaxes(2,3)[o_,o_,v_,v_])

                # Compute new total energy gradient.
                dE_dH_tot_proj = dE_dH_proj + dE_dH_HF

                # Compute convergence data.
                rms_dt1_dH = oe.contract('ia,ia->', dt1_dH_old - dt1_dH, dt1_dH_old - dt1_dH)
                rms_dt1_dH = np.sqrt(rms_dt1_dH)

                rms_dt2_dH = oe.contract('ijab,ijab->', dt2_dH_old - dt2_dH, dt2_dH_old - dt2_dH)
                rms_dt2_dH = np.sqrt(rms_dt2_dH)
                delta_dE_dH_proj = dE_dH_proj_old - dE_dH_proj

                if print_level > 0:
                    print(" %02d %20.12f %20.12f %20.12f %20.12f %20.12f" % (iteration, dE_dH_proj, dE_dH_tot_proj, delta_dE_dH_proj, rms_dt1_dH, rms_dt2_dH))

                if iteration > 1:
                    if abs(delta_dE_dH_proj) < self.parameters['e_convergence'] and rms_dt1_dH < self.parameters['d_convergence'] and rms_dt2_dH < self.parameters['d_convergence']:
                        #print("Convergence criteria met.")
                        break
                if iteration == self.parameters['max_iterations']:
                    if abs(delta_dE_dH_proj) > self.parameters['e_convergence'] or rms_dt1_dH > self.parameters['d_convergence'] or rms_dt2_dH > self.parameters['d_convergence']:
                        print("Not converged.")
                iteration += 1

            if print_level > 0:
                print("\nMagnetic Field Perturbation Data:")
                print("Cartesian: ", a)
                print("Maximum dt1/dH: ", np.max(dt1_dH))
                print("Maximum dt2/dH: ", np.max(dt2_dH))

            dT1_dH.append(dt1_dH)
            dT2_dH.append(dt2_dH)


        kernel_R = self._build_cphf_kernel(m, ORBITAL_RESPONSE['geom'])

        # DIIS for amplitude derivatives and AAT contractions, one atom at a time so the skeleton two-electron
        # derivatives of only one atom are held.
        for N1 in atoms:
            skeleton_R = self._skeleton_derivatives(m, 'geom', atom=N1)
            U_R_atom = self._solve_cphf(m, kernel_R, skeleton_R.F, skeleton_R.S, orbitals)
            for a in range(3):
                U_R = U_R_atom[a]
                h_core = skeleton_R.h[a]
                S_core_a = skeleton_R.S[a]
                ERI_core_a = skeleton_R.ERI[a]
                half_S_core_a = skeleton_R.half_S[a]

                df_dR = self._fock_derivative(m, kernel_R, U_R, skeleton_R.F[a], S_core_a)
                dERI_dR = self._eri_derivative(m, kernel_R, U_R, ERI_core_a)

                # Compute CISD energy gradient.
                dE_dR = oe.contract('pq,pq->', df_dR[t_,t_], D_pq) + oe.contract('pqrs,pqrs->', dERI_dR[t_,t_,t_,t_], D_pqrs)

                # Computing the HF energy gradient.
                dE_dR_HF = 2 * oe.contract('ii->', h_core[o,o])
                dE_dR_HF += oe.contract('ijij->', 2 * ERI_core_a[o,o,o,o] - ERI_core_a.swapaxes(2,3)[o,o,o,o])
                dE_dR_HF -= 2 * oe.contract('ii,i->', S_core_a[o,o], self.wfn.eps[o])
                dE_dR_HF += Nuc_Gradient[N1][a]

                dE_dR_tot = dE_dR + dE_dR_HF

                # Compute dT1_dR guess amplitudes.
                dt1_dR = -dE_dR * t1
                dt1_dR -= oe.contract('ji,ja->ia', df_dR[o_,o_], t1)
                dt1_dR += oe.contract('ab,ib->ia', df_dR[v_,v_], t1)
                dt1_dR += oe.contract('jabi,jb->ia', 2.0 * dERI_dR[o_,v_,v_,o_] - dERI_dR.swapaxes(2,3)[o_,v_,v_,o_], t1) 
                dt1_dR += oe.contract('jb,ijab->ia', df_dR[o_,v_], 2.0 * t2 - t2.swapaxes(2,3))
                dt1_dR += oe.contract('ajbc,ijbc->ia', 2.0 * dERI_dR[v_,o_,v_,v_] - dERI_dR.swapaxes(2,3)[v_,o_,v_,v_], t2)
                dt1_dR -= oe.contract('kjib,kjab->ia', 2.0 * dERI_dR[o_,o_,o_,v_] - dERI_dR.swapaxes(2,3)[o_,o_,o_,v_], t2)
                dt1_dR /= wfn_CISD.D_ia

                # Compute dT2_dR guess amplitudes.
                dt2_dR = -dE_dR * t2
                dt2_dR += oe.contract('abcj,ic->ijab', dERI_dR[v_,v_,v_,o_], t1) 
                dt2_dR += oe.contract('abic,jc->ijab', dERI_dR[v_,v_,o_,v_], t1) 
                dt2_dR -= oe.contract('kbij,ka->ijab', dERI_dR[o_,v_,o_,o_], t1) 
                dt2_dR -= oe.contract('akij,kb->ijab', dERI_dR[v_,o_,o_,o_], t1) 
                dt2_dR += oe.contract('ac,ijcb->ijab', df_dR[v_,v_], t2) 
                dt2_dR += oe.contract('bc,ijac->ijab', df_dR[v_,v_], t2) 
                dt2_dR -= oe.contract('ki,kjab->ijab', df_dR[o_,o_], t2) 
                dt2_dR -= oe.contract('kj,ikab->ijab', df_dR[o_,o_], t2) 
                dt2_dR += oe.contract('klij,klab->ijab', dERI_dR[o_,o_,o_,o_], t2) 
                dt2_dR += oe.contract('abcd,ijcd->ijab', dERI_dR[v_,v_,v_,v_], t2)    
                dt2_dR -= oe.contract('kbcj,ikca->ijab', dERI_dR[o_,v_,v_,o_], t2) 
                dt2_dR += oe.contract('kaci,kjcb->ijab', 2.0 * dERI_dR[o_,v_,v_,o_] - dERI_dR.swapaxes(2,3)[o_,v_,v_,o_], t2) 
                dt2_dR -= oe.contract('kbic,kjac->ijab', dERI_dR[o_,v_,o_,v_], t2)
                dt2_dR -= oe.contract('kaci,kjbc->ijab', dERI_dR[o_,v_,v_,o_], t2)
                dt2_dR += oe.contract('kbcj,ikac->ijab', 2.0 * dERI_dR[o_,v_,v_,o_] - dERI_dR.swapaxes(2,3)[o_,v_,v_,o_], t2) 
                dt2_dR -= oe.contract('kajc,ikcb->ijab', dERI_dR[o_,v_,o_,v_], t2)
                dt2_dR /= wfn_CISD.D_ijab

                # Solve for initial CISD energy gradient.
                dE_dR_proj =  2.0 * oe.contract('ia,ia->', t1, df_dR[o_,v_]) + oe.contract('ijab,ijab->', t2, 2.0 * dERI_dR[o_,o_,v_,v_] - dERI_dR.swapaxes(2,3)[o_,o_,v_,v_])
                dE_dR_proj += 2.0 * oe.contract('ia,ia->', dt1_dR, F[o_,v_]) + oe.contract('ijab,ijab->', dt2_dR, 2.0 * ERI[o_,o_,v_,v_] - ERI.swapaxes(2,3)[o_,o_,v_,v_])
                dt1_dR = dt1_dR.copy()
                dt2_dR = dt2_dR.copy()                

                # Start iterative procedure.
                iteration = 1
                while iteration <= self.parameters['max_iterations']:
                    dE_dR_proj_old = dE_dR_proj
                    dt1_dR_old = dt1_dR.copy()
                    dt2_dR_old = dt2_dR.copy()

                    # Solving for the derivative residuals.
                    dRt1_dR = df_dR.copy().swapaxes(0,1)[o_,v_]

                    dRt1_dR -= dE_dR_proj * t1
                    dRt1_dR -= oe.contract('ji,ja->ia', df_dR[o_,o_], t1)
                    dRt1_dR += oe.contract('ab,ib->ia', df_dR[v_,v_], t1)
                    dRt1_dR += oe.contract('jabi,jb->ia', 2.0 * dERI_dR[o_,v_,v_,o_] - dERI_dR.swapaxes(2,3)[o_,v_,v_,o_], t1)
                    dRt1_dR += oe.contract('jb,ijab->ia', df_dR[o_,v_], 2.0 * t2 - t2.swapaxes(2,3))
                    dRt1_dR += oe.contract('ajbc,ijbc->ia', 2.0 * dERI_dR[v_,o_,v_,v_] - dERI_dR.swapaxes(2,3)[v_,o_,v_,v_], t2)
                    dRt1_dR -= oe.contract('kjib,kjab->ia', 2.0 * dERI_dR[o_,o_,o_,v_] - dERI_dR.swapaxes(2,3)[o_,o_,o_,v_], t2)

                    dRt1_dR -= E_CISD * dt1_dR
                    dRt1_dR -= oe.contract('ji,ja->ia', F[o_,o_], dt1_dR)
                    dRt1_dR += oe.contract('ab,ib->ia', F[v_,v_], dt1_dR)
                    dRt1_dR += oe.contract('jabi,jb->ia', 2.0 * ERI[o_,v_,v_,o_] - ERI.swapaxes(2,3)[o_,v_,v_,o_], dt1_dR)
                    dRt1_dR += oe.contract('jb,ijab->ia', F[o_,v_], 2.0 * dt2_dR - dt2_dR.swapaxes(2,3))
                    dRt1_dR += oe.contract('ajbc,ijbc->ia', 2.0 * ERI[v_,o_,v_,v_] - ERI.swapaxes(2,3)[v_,o_,v_,v_], dt2_dR)
                    dRt1_dR -= oe.contract('kjib,kjab->ia', 2.0 * ERI[o_,o_,o_,v_] - ERI.swapaxes(2,3)[o_,o_,o_,v_], dt2_dR)

                    dRt2_dR = dERI_dR.copy().swapaxes(0,2).swapaxes(1,3)[o_,o_,v_,v_]

                    dRt2_dR -= dE_dR_proj * t2
                    dRt2_dR += oe.contract('abcj,ic->ijab', dERI_dR[v_,v_,v_,o_], t1)
                    dRt2_dR += oe.contract('abic,jc->ijab', dERI_dR[v_,v_,o_,v_], t1)
                    dRt2_dR -= oe.contract('kbij,ka->ijab', dERI_dR[o_,v_,o_,o_], t1)
                    dRt2_dR -= oe.contract('akij,kb->ijab', dERI_dR[v_,o_,o_,o_], t1)
                    dRt2_dR += oe.contract('ac,ijcb->ijab', df_dR[v_,v_], t2)
                    dRt2_dR += oe.contract('bc,ijac->ijab', df_dR[v_,v_], t2)
                    dRt2_dR -= oe.contract('ki,kjab->ijab', df_dR[o_,o_], t2)
                    dRt2_dR -= oe.contract('kj,ikab->ijab', df_dR[o_,o_], t2)
                    dRt2_dR += oe.contract('klij,klab->ijab', dERI_dR[o_,o_,o_,o_], t2)
                    dRt2_dR += oe.contract('abcd,ijcd->ijab', dERI_dR[v_,v_,v_,v_], t2)
                    dRt2_dR -= oe.contract('kbcj,ikca->ijab', dERI_dR[o_,v_,v_,o_], t2)
                    dRt2_dR += oe.contract('kaci,kjcb->ijab', 2.0 * dERI_dR[o_,v_,v_,o_] - dERI_dR.swapaxes(2,3)[o_,v_,v_,o_], t2)
                    dRt2_dR -= oe.contract('kbic,kjac->ijab', dERI_dR[o_,v_,o_,v_], t2)
                    dRt2_dR -= oe.contract('kaci,kjbc->ijab', dERI_dR[o_,v_,v_,o_], t2)
                    dRt2_dR += oe.contract('kbcj,ikac->ijab', 2.0 * dERI_dR[o_,v_,v_,o_] - dERI_dR.swapaxes(2,3)[o_,v_,v_,o_], t2)
                    dRt2_dR -= oe.contract('kajc,ikcb->ijab', dERI_dR[o_,v_,o_,v_], t2)

                    dRt2_dR -= E_CISD * dt2_dR
                    dRt2_dR += oe.contract('abcj,ic->ijab', ERI[v_,v_,v_,o_], dt1_dR)
                    dRt2_dR += oe.contract('abic,jc->ijab', ERI[v_,v_,o_,v_], dt1_dR)
                    dRt2_dR -= oe.contract('kbij,ka->ijab', ERI[o_,v_,o_,o_], dt1_dR)
                    dRt2_dR -= oe.contract('akij,kb->ijab', ERI[v_,o_,o_,o_], dt1_dR)
                    dRt2_dR += oe.contract('ac,ijcb->ijab', F[v_,v_], dt2_dR)
                    dRt2_dR += oe.contract('bc,ijac->ijab', F[v_,v_], dt2_dR)
                    dRt2_dR -= oe.contract('ki,kjab->ijab', F[o_,o_], dt2_dR)
                    dRt2_dR -= oe.contract('kj,ikab->ijab', F[o_,o_], dt2_dR)
                    dRt2_dR += oe.contract('klij,klab->ijab', ERI[o_,o_,o_,o_], dt2_dR)
                    dRt2_dR += oe.contract('abcd,ijcd->ijab', ERI[v_,v_,v_,v_], dt2_dR)
                    dRt2_dR -= oe.contract('kbcj,ikca->ijab', ERI[o_,v_,v_,o_], dt2_dR)
                    dRt2_dR += oe.contract('kaci,kjcb->ijab', 2.0 * ERI[o_,v_,v_,o_] - ERI.swapaxes(2,3)[o_,v_,v_,o_], dt2_dR)
                    dRt2_dR -= oe.contract('kbic,kjac->ijab', ERI[o_,v_,o_,v_], dt2_dR)
                    dRt2_dR -= oe.contract('kaci,kjbc->ijab', ERI[o_,v_,v_,o_], dt2_dR)
                    dRt2_dR += oe.contract('kbcj,ikac->ijab', 2.0 * ERI[o_,v_,v_,o_] - ERI.swapaxes(2,3)[o_,v_,v_,o_], dt2_dR)
                    dRt2_dR -= oe.contract('kajc,ikcb->ijab', ERI[o_,v_,o_,v_], dt2_dR)

                    dt1_dR += dRt1_dR / wfn_CISD.D_ia
                    dt2_dR += dRt2_dR / wfn_CISD.D_ijab

                    # Perform DIIS extrapolation.
                    if self.parameters['DIIS']:
                        occ = len(dt1_dR)
                        vir = len(dt1_dR[0])
                        dt1_dR_flat = len(np.reshape(dt1_dR, (-1)))
                        dt2_dR_flat = len(np.reshape(dt2_dR, (-1)))
                        res_vec = np.concatenate((np.reshape(dRt1_dR, (-1)), np.reshape(dRt2_dR, (-1))))
                        t_vec = np.concatenate((np.reshape(dt1_dR, (-1)), np.reshape(dt2_dR, (-1))))
                        if iteration == 1:
                            t_iter = np.atleast_2d(t_vec).T
                            e_iter = np.atleast_2d(res_vec).T
                        t_vec, e_iter, t_iter = solve_general_DIIS(self.parameters, res_vec, t_vec, e_iter, t_iter, iteration)
                        dt1_dR = np.reshape(t_vec[0:dt1_dR_flat], (occ, vir))
                        dt2_dR = np.reshape(t_vec[dt1_dR_flat:], (occ, occ, vir, vir))

                    # Compute new CISD energy gradient.
                    dE_dR_proj =  2.0 * oe.contract('ia,ia->', t1, df_dR[o_,v_]) + oe.contract('ijab,ijab->', t2, 2.0 * dERI_dR[o_,o_,v_,v_] - dERI_dR.swapaxes(2,3)[o_,o_,v_,v_])
                    dE_dR_proj += 2.0 * oe.contract('ia,ia->', dt1_dR, F[o_,v_]) + oe.contract('ijab,ijab->', dt2_dR, 2.0 * ERI[o_,o_,v_,v_] - ERI.swapaxes(2,3)[o_,o_,v_,v_])

                    # Compute new total energy gradient.
                    dE_dR_tot_proj = dE_dR_proj + dE_dR_HF

                    # Compute convergence data.
                    rms_dt1_dR = oe.contract('ia,ia->', dt1_dR_old - dt1_dR, dt1_dR_old - dt1_dR) 
                    rms_dt1_dR = np.sqrt(rms_dt1_dR)

                    rms_dt2_dR = oe.contract('ijab,ijab->', dt2_dR_old - dt2_dR, dt2_dR_old - dt2_dR) 
                    rms_dt2_dR = np.sqrt(rms_dt2_dR)
                    delta_dE_dR_proj = dE_dR_proj_old - dE_dR_proj

                    if print_level > 0:
                        print(" %02d %20.12f %20.12f %20.12f %20.12f %20.12f" % (iteration, dE_dR_proj, dE_dR_tot_proj, delta_dE_dR_proj, rms_dt1_dR, rms_dt2_dR))

                    if iteration > 1:
                        if abs(delta_dE_dR_proj) < self.parameters['e_convergence'] and rms_dt1_dR < self.parameters['d_convergence'] and rms_dt2_dR < self.parameters['d_convergence']:
                            #print("Convergence criteria met.")
                            break
                    if iteration == self.parameters['max_iterations']:
                        if abs(delta_dE_dR_proj) > self.parameters['e_convergence'] or rms_dt1_dR > self.parameters['d_convergence'] or rms_dt2_dR > self.parameters['d_convergence']:
                            print("Not converged.")
                    iteration += 1

                if print_level > 0:
                    print("\nNuclear Perturbation Data:")
                    print("Atom: ", N1)
                    print("Cartesian: ", a)
                    print("Maximum dt1/dR: ", np.max(dt1_dR))
                    print("Maximum dt2/dR: ", np.max(dt2_dR))

                # Compute derivative of the normalization factor.
                N_R = - (1 / np.sqrt((1 + 2*oe.contract('ia,ia', np.conjugate(t1), t1) + oe.contract('ijab,ijab', np.conjugate(t2), 2*t2 - t2.swapaxes(2,3)))**3))
                N_R *= 0.5 * (2*oe.contract('ia,ia', np.conjugate(dt1_dR), t1) + 2*oe.contract('ia,ia', dt1_dR, np.conjugate(t1)) + oe.contract('ijab,ijab', np.conjugate(dt2_dR), 2*t2 - t2.swapaxes(2,3)) + oe.contract('ijab,ijab', dt2_dR, np.conjugate(2*t2 - t2.swapaxes(2,3))))

                for beta in range(0,3):
                    #Setting up AAT indexing.
                    lambda_alpha = 3 * N1 + a

                    if orbitals == 'canonical':
                        # Computing the Hartree-Fock term of the AAT.
                        AAT_HF[lambda_alpha][beta] += N**2 * 2 * oe.contract("em,em", U_H[beta][v_, o], U_R[v_, o] + half_S_core_a[o, v_].T)

                        # Singles/Refence terms.
                        AAT_S0[lambda_alpha][beta] += N**2 * 2 * oe.contract("ia,ai", dt1_dR, U_H[beta][v_,o_])

                        AAT_S0[lambda_alpha][beta] += N**2 * 2 * oe.contract("ia,ei,ea", t1, U_H[beta][v_,o_], U_R[v_,v_] + half_S_core_a[v_,v_].T)
                        AAT_S0[lambda_alpha][beta] -= N**2 * 2 * oe.contract("ia,am,im", t1, U_H[beta][v_,o], U_R[o_,o] + half_S_core_a[o,o_].T)

                        # Reference/Singles terms.
                        AAT_0S[lambda_alpha][beta] += N**2 * 2 * oe.contract("kc,ck", dT1_dH[beta], U_R[v_,o_] + half_S_core_a[o_,v_].T)

                        AAT_0S[lambda_alpha][beta] += N**2 * 2 * oe.contract("kc,fc,fk", t1, U_H[beta][v_,v_], U_R[v_,o_] + half_S_core_a[o_,v_].T) # Canonical
                        AAT_0S[lambda_alpha][beta] -= N**2 * 2 * oe.contract("kc,kn,cn", t1, U_H[beta][o_,o], U_R[v_,o] + half_S_core_a[o,v_].T)                

                        # Singles/Singles terms.
                        AAT_SS[lambda_alpha][beta] += N**2 * 2 * oe.contract("ia,ia", dt1_dR, dT1_dH[beta])

                        AAT_SS[lambda_alpha][beta] += N**2 * 2 * oe.contract("kc,cf,kf", dt1_dR, U_H[beta][v_,v_], t1) # Canonical
                        AAT_SS[lambda_alpha][beta] -= N**2 * 2 * oe.contract("kc,nk,nc", dt1_dR, U_H[beta][o_,o_], t1) # Canonical

                        AAT_SS[lambda_alpha][beta] += N**2 * 2 * oe.contract("ia,ae,ie", dT1_dH[beta], U_R[v_,v_] + half_S_core_a[v_,v_].T, t1)
                        AAT_SS[lambda_alpha][beta] -= N**2 * 2 * oe.contract("ia,mi,ma", dT1_dH[beta], U_R[o_,o_] + half_S_core_a[o_,o_].T, t1)

                        AAT_SS[lambda_alpha][beta] += N**2 * 2 * oe.contract("kc,fc,fa,ka", t1, U_H[beta][v_,v_], U_R[v_,v_] + half_S_core_a[v_,v_].T, t1) # Canonical
                        AAT_SS[lambda_alpha][beta] -= N**2 * 2 * oe.contract("kc,fc,ik,if", t1, U_H[beta][v_,v_], U_R[o_,o_] + half_S_core_a[o_,o_].T, t1) # Canonical    # TPD Contributor - Remove
                        AAT_SS[lambda_alpha][beta] -= N**2 * 2 * oe.contract("kc,kn,ca,na", t1, U_H[beta][o_,o_], U_R[v_,v_] + half_S_core_a[v_,v_].T, t1) # Canonical    # TPD Contributor - Remove
                        AAT_SS[lambda_alpha][beta] += N**2 * 2 * oe.contract("kc,kn,in,ic", t1, U_H[beta][o_,o], U_R[o_,o] + half_S_core_a[o,o_].T, t1)
                        AAT_SS[lambda_alpha][beta] += N**2 * 4 * oe.contract("kc,kc,ia,ia", t1, U_H[beta][o_,v_], U_R[o_,v_] + half_S_core_a[v_,o_].T, t1)                # TPD Contributor - Remove
                        AAT_SS[lambda_alpha][beta] += N**2 * 4 * oe.contract("kc,fn,fn,kc", t1, U_H[beta][v_,o], U_R[v_,o] + half_S_core_a[o,v_].T, t1)
                        AAT_SS[lambda_alpha][beta] -= N**2 * 2 * oe.contract("kc,fn,fk,nc", t1, U_H[beta][v_,o_], U_R[v_,o_] + half_S_core_a[o_,v_].T, t1)
                        AAT_SS[lambda_alpha][beta] -= N**2 * 2 * oe.contract("kc,fn,cn,kf", t1, U_H[beta][v_,o], U_R[v_,o] + half_S_core_a[o,v_].T, t1)
                        AAT_SS[lambda_alpha][beta] += N**2 * 4 * oe.contract("kc,fn,ck,nf", t1, U_H[beta][v_,o_], U_R[v_,o_] + half_S_core_a[o_,v_].T, t1)                # TPD Contributor - Remove

                        # Doubles/Singles terms.
                        AAT_DS[lambda_alpha][beta] += N**2 * 2 * oe.contract("ijab,bj,ia", 2*dt2_dR - dt2_dR.swapaxes(2,3), U_H[beta][v_,o_], t1)

                        AAT_DS[lambda_alpha][beta] += N**2 * 2 * oe.contract("kc,ia,ikac", dT1_dH[beta], U_R[o_,v_] + half_S_core_a[v_,o_].T, 2*t2 - t2.swapaxes(2,3))

                        AAT_DS[lambda_alpha][beta] += N**2 * 2 * oe.contract("kc,fc,ia,ikaf", t1, U_H[beta][v_,v_], U_R[o_,v_] + half_S_core_a[v_,o_].T, 2*t2 - t2.swapaxes(2,3)) # Canonical # TPD Contributor - Remove
                        AAT_DS[lambda_alpha][beta] -= N**2 * 2 * oe.contract("kc,kn,ia,inac", t1, U_H[beta][o_,o_], U_R[o_,v_] + half_S_core_a[v_,o_].T, 2*t2 - t2.swapaxes(2,3)) # Canonical # TPD Contributor - Remove
                        AAT_DS[lambda_alpha][beta] -= N**2 * 2 * oe.contract("kc,fn,ik,incf", t1, U_H[beta][v_,o_], U_R[o_,o_] + half_S_core_a[o_,o_].T, 2*t2 - t2.swapaxes(2,3))             # TPD Contributor - Remove
                        AAT_DS[lambda_alpha][beta] -= N**2 * 2 * oe.contract("kc,fn,in,ikfc", t1, U_H[beta][v_,o], U_R[o_,o] + half_S_core_a[o,o_].T, 2*t2 - t2.swapaxes(2,3))
                        AAT_DS[lambda_alpha][beta] += N**2 * 2 * oe.contract("kc,fn,ca,knaf", t1, U_H[beta][v_,o_], U_R[v_,v_] + half_S_core_a[v_,v_].T, 2*t2 - t2.swapaxes(2,3))             # TPD Contributor - Remove
                        AAT_DS[lambda_alpha][beta] += N**2 * 2 * oe.contract("kc,fn,fa,knca", t1, U_H[beta][v_,o_], U_R[v_,v_] + half_S_core_a[v_,v_].T, 2*t2 - t2.swapaxes(2,3))

                        # Singles/Doubles terms.
                        AAT_SD[lambda_alpha][beta] += N**2 * 2 * oe.contract("ia,kc,ikac", dt1_dR, U_H[beta][o_,v_], 2*t2 - t2.swapaxes(2,3))

                        AAT_SD[lambda_alpha][beta] += N**2 * 2 * oe.contract("klcd,dl,kc", 2*dT2_dH[beta] - dT2_dH[beta].swapaxes(2,3), U_R[v_,o_] + half_S_core_a[o_,v_].T, t1)

                        AAT_SD[lambda_alpha][beta] += N**2 * 2 * oe.contract("ia,kc,ea,kice", t1, U_H[beta][o_,v_], U_R[v_,v_] + half_S_core_a[v_,v_].T, 2*t2 - t2.swapaxes(2,3))             # TPD Contributor - Remove
                        AAT_SD[lambda_alpha][beta] -= N**2 * 2 * oe.contract("ia,kc,im,kmca", t1, U_H[beta][o_,v_], U_R[o_,o_] + half_S_core_a[o_,o_].T, 2*t2 - t2.swapaxes(2,3))             # TPD Contributor - Remove
                        AAT_SD[lambda_alpha][beta] += N**2 * 2 * oe.contract("ia,ac,em,imce", t1, U_H[beta][v_,v_], U_R[v_,o_] + half_S_core_a[o_,v_].T, 2*t2 - t2.swapaxes(2,3)) # Canonical # TPD Contributor - Remove
                        AAT_SD[lambda_alpha][beta] += N**2 * 2 * oe.contract("ia,ec,em,imac", t1, U_H[beta][v_,v_], U_R[v_,o_] + half_S_core_a[o_,v_].T, 2*t2 - t2.swapaxes(2,3)) # Canonical
                        AAT_SD[lambda_alpha][beta] -= N**2 * 2 * oe.contract("ia,ki,em,kmae", t1, U_H[beta][o_,o_], U_R[v_,o_] + half_S_core_a[o_,v_].T, 2*t2 - t2.swapaxes(2,3)) # Canonical # TPD Contributor - Remove
                        AAT_SD[lambda_alpha][beta] -= N**2 * 2 * oe.contract("ia,km,em,kiea", t1, U_H[beta][o_,o], U_R[v_,o] + half_S_core_a[o,v_].T, 2*t2 - t2.swapaxes(2,3))

                        # Doubles/Doubles terms.
                        AAT_DD[lambda_alpha][beta] += N**2 * oe.contract("ijab,ijab", 2*dt2_dR - dt2_dR.swapaxes(2,3), dT2_dH[beta])

                        AAT_DD[lambda_alpha][beta] -= N**2 * 2 * oe.contract("ijab,kjab,ki", 2*dt2_dR - dt2_dR.swapaxes(2,3), t2, U_H[beta][o_, o_]) # Canonical
                        AAT_DD[lambda_alpha][beta] += N**2 * 2 * oe.contract("ijab,ijcb,ac", 2*dt2_dR - dt2_dR.swapaxes(2,3), t2, U_H[beta][v_, v_]) # Canonical

                        AAT_DD[lambda_alpha][beta] -= N**2 * 2 * oe.contract("klcd,mlcd,mk", 2*dT2_dH[beta] - dT2_dH[beta].swapaxes(2,3), t2, U_R[o_, o_] + half_S_core_a[o_, o_].T)
                        AAT_DD[lambda_alpha][beta] += N**2 * 2 * oe.contract("klcd,kled,ce", 2*dT2_dH[beta] - dT2_dH[beta].swapaxes(2,3), t2, U_R[v_, v_] + half_S_core_a[v_, v_].T)

                        AAT_DD[lambda_alpha][beta] += N**2 * 2 * oe.contract("ijab,kjab,km,im", t2, 2*t2 - t2.swapaxes(2,3), U_H[beta][o_, o], U_R[o_, o] + half_S_core_a[o, o_].T)
                        AAT_DD[lambda_alpha][beta] += N**2 * 2 * oe.contract("ijab,ijcb,ec,ea", t2, 2*t2 - t2.swapaxes(2,3), U_H[beta][v_, v_], U_R[v_, v_] + half_S_core_a[v_, v_].T) # Canonical
                        AAT_DD[lambda_alpha][beta] += N**2 * 2 * oe.contract("ijab,ijab,em,em", t2, 2*t2 - t2.swapaxes(2,3), U_H[beta][v_, o], U_R[v_, o] + half_S_core_a[o, v_].T)
                        AAT_DD[lambda_alpha][beta] -= N**2 * 2 * oe.contract("ijab,imab,ej,em", t2, 2*t2 - t2.swapaxes(2,3), U_H[beta][v_, o_], U_R[v_, o_] + half_S_core_a[o_, v_].T)
                        AAT_DD[lambda_alpha][beta] -= N**2 * 2 * oe.contract("ijab,ijae,bm,em", t2, 2*t2 - t2.swapaxes(2,3), U_H[beta][v_, o], U_R[v_, o] + half_S_core_a[o, v_].T)

                        # Adding terms for full normalization. 
                        if normalization == 'full':
                            AAT_Norm[lambda_alpha][beta] -= N * N_R * 2 * oe.contract("ijab,kjab,ki", 2*t2 - t2.swapaxes(2,3), t2, U_H[beta][o_, o_]) # Canonical
                            AAT_Norm[lambda_alpha][beta] += N * N_R * 2 * oe.contract("ijab,ijcb,ac", 2*t2 - t2.swapaxes(2,3), t2, U_H[beta][v_, v_]) # Canonical
                            AAT_Norm[lambda_alpha][beta] += N * N_R * 1 * oe.contract("ijab,ijab", 2*t2 - t2.swapaxes(2,3), dT2_dH[beta])

                            AAT_Norm[lambda_alpha][beta] += N * N_R * 2 * oe.contract("ia,ai", t1, U_H[beta][v_, o_])
                            AAT_Norm[lambda_alpha][beta] += N * N_R * 2 * oe.contract("kc,kc", t1, U_H[beta][o_, v_])
                            AAT_Norm[lambda_alpha][beta] += N * N_R * 2 * oe.contract("ia,ia", t1, dT1_dH[beta])
                            AAT_Norm[lambda_alpha][beta] += N * N_R * 2 * oe.contract("kc,cf,kf", t1, U_H[beta][v_,v_], t1) # Canonical
                            AAT_Norm[lambda_alpha][beta] -= N * N_R * 2 * oe.contract("kc,nk,nc", t1, U_H[beta][o_,o_], t1) # Canonical
                            AAT_Norm[lambda_alpha][beta] += N * N_R * 2 * oe.contract("ijab,bj,ia", 2*t2 - t2.swapaxes(2,3), U_H[beta][v_,o_], t1)
                            AAT_Norm[lambda_alpha][beta] += N * N_R * 2 * oe.contract("ia,kc,ikac", t1, U_H[beta][o_,v_], 2*t2 - t2.swapaxes(2,3))

                    if orbitals == 'non-canonical':
                        # Computing the Hartree-Fock term of the AAT.
                        AAT_HF[lambda_alpha][beta] += N**2 * 2 * oe.contract("em,em", U_H[beta][v_, o], U_R[v_, o] + half_S_core_a[o, v_].T)

                        # Singles/Refence terms.
                        AAT_S0[lambda_alpha][beta] += N**2 * 2 * oe.contract("ia,ai", dt1_dR, U_H[beta][v_,o_])

                        AAT_S0[lambda_alpha][beta] += N**2 * 2 * oe.contract("ia,ei,ea", t1, U_H[beta][v_,o_], U_R[v_,v_] + half_S_core_a[v_,v_].T)
                        AAT_S0[lambda_alpha][beta] -= N**2 * 2 * oe.contract("ia,am,im", t1, U_H[beta][v_,o], U_R[o_,o] + half_S_core_a[o,o_].T)

                        # Reference/Singles terms.
                        AAT_0S[lambda_alpha][beta] += N**2 * 2 * oe.contract("ia,ai", dT1_dH[beta], U_R[v_,o_] + half_S_core_a[o_,v_].T)

                        AAT_0S[lambda_alpha][beta] -= N**2 * 2 * oe.contract("ia,im,am", t1, U_H[beta][o_,o], U_R[v_,o] + half_S_core_a[o,v_].T)

                        # Singles/Singles terms.
                        AAT_SS[lambda_alpha][beta] += N**2 * 2 * oe.contract("ia,ia", dt1_dR, dT1_dH[beta])

                        AAT_SS[lambda_alpha][beta] += N**2 * 2 * oe.contract("ia,ae,ie", dT1_dH[beta], U_R[v_,v_] + half_S_core_a[v_,v_].T, t1)
                        AAT_SS[lambda_alpha][beta] -= N**2 * 2 * oe.contract("ia,mi,ma", dT1_dH[beta], U_R[o_,o_] + half_S_core_a[o_,o_].T, t1)

                        AAT_SS[lambda_alpha][beta] += N**2 * 2 * oe.contract("ia,im,km,ka", t1, U_H[beta][o_,o], U_R[o_,o] + half_S_core_a[o,o_].T, t1)
                        AAT_SS[lambda_alpha][beta] += N**2 * 4 * oe.contract("ia,ia,kc,kc", t1, U_H[beta][o_,v_], U_R[o_,v_] + half_S_core_a[v_,o_].T, t1)
                        AAT_SS[lambda_alpha][beta] += N**2 * 4 * oe.contract("ia,em,em,ia", t1, U_H[beta][v_,o], U_R[v_,o] + half_S_core_a[o,v_].T, t1)
                        AAT_SS[lambda_alpha][beta] -= N**2 * 2 * oe.contract("ia,em,ei,ma", t1, U_H[beta][v_,o_], U_R[v_,o_] + half_S_core_a[o_,v_].T, t1)
                        AAT_SS[lambda_alpha][beta] -= N**2 * 2 * oe.contract("ia,em,am,ie", t1, U_H[beta][v_,o], U_R[v_,o] + half_S_core_a[o,v_].T, t1)
                        AAT_SS[lambda_alpha][beta] += N**2 * 4 * oe.contract("ia,em,ai,me", t1, U_H[beta][v_,o_], U_R[v_,o_] + half_S_core_a[o_,v_].T, t1)

                        # Doubles/Singles terms.
                        AAT_DS[lambda_alpha][beta] += N**2 * 2 * oe.contract("ijab,bj,ia", 2*dt2_dR - dt2_dR.swapaxes(2,3), U_H[beta][v_,o_], t1)

                        AAT_DS[lambda_alpha][beta] += N**2 * 2 * oe.contract("ia,kc,ikac", dT1_dH[beta], U_R[o_,v_] + half_S_core_a[v_,o_].T, 2*t2 - t2.swapaxes(2,3))

                        AAT_DS[lambda_alpha][beta] -= N**2 * 2 * oe.contract("ia,em,km,kiea", t1, U_H[beta][v_,o], U_R[o_,o] + half_S_core_a[o,o_].T, 2*t2 - t2.swapaxes(2,3))
                        AAT_DS[lambda_alpha][beta] += N**2 * 2 * oe.contract("ia,em,ec,imac", t1, U_H[beta][v_,o_], U_R[v_,v_] + half_S_core_a[v_,v_].T, 2*t2 - t2.swapaxes(2,3))

                        # Singles/Doubles terms.
                        AAT_SD[lambda_alpha][beta] += N**2 * 2 * oe.contract("ia,kc,ikac", dt1_dR, U_H[beta][o_,v_], 2*t2 - t2.swapaxes(2,3))

                        AAT_SD[lambda_alpha][beta] += N**2 * 2 * oe.contract("ijab,bj,ia", 2*dT2_dH[beta] - dT2_dH[beta].swapaxes(2,3), U_R[v_,o_] + half_S_core_a[o_,v_].T, t1)

                        AAT_SD[lambda_alpha][beta] -= N**2 * 2 * oe.contract("ia,km,em,kiea", t1, U_H[beta][o_,o], U_R[v_,o] + half_S_core_a[o,v_].T, 2*t2 - t2.swapaxes(2,3))

                        # Doubles/Doubles terms.
                        AAT_DD[lambda_alpha][beta] += N**2 * oe.contract("ijab,ijab", 2*dt2_dR - dt2_dR.swapaxes(2,3), dT2_dH[beta])

                        AAT_DD[lambda_alpha][beta] -= N**2 * 2 * oe.contract("ijab,kjab,ki", 2*dT2_dH[beta] - dT2_dH[beta].swapaxes(2,3), t2, U_R[o_, o_] + half_S_core_a[o_, o_].T)
                        AAT_DD[lambda_alpha][beta] += N**2 * 2 * oe.contract("ijab,ijcb,ac", 2*dT2_dH[beta] - dT2_dH[beta].swapaxes(2,3), t2, U_R[v_, v_] + half_S_core_a[v_, v_].T)

                        AAT_DD[lambda_alpha][beta] += N**2 * 2 * oe.contract("ijab,kjab,km,im", t2, 2*t2 - t2.swapaxes(2,3), U_H[beta][o_, o], U_R[o_, o] + half_S_core_a[o, o_].T)
                        AAT_DD[lambda_alpha][beta] += N**2 * 2 * oe.contract("ijab,ijab,em,em", t2, 2*t2 - t2.swapaxes(2,3), U_H[beta][v_, o], U_R[v_, o] + half_S_core_a[o, v_].T)
                        AAT_DD[lambda_alpha][beta] -= N**2 * 2 * oe.contract("ijab,imab,ej,em", t2, 2*t2 - t2.swapaxes(2,3), U_H[beta][v_, o_], U_R[v_, o_] + half_S_core_a[o_, v_].T)
                        AAT_DD[lambda_alpha][beta] -= N**2 * 2 * oe.contract("ijab,ijae,bm,em", t2, 2*t2 - t2.swapaxes(2,3), U_H[beta][v_, o], U_R[v_, o] + half_S_core_a[o, v_].T)

                        # Adding terms for full normalization. 
                        if normalization == 'full':
                            AAT_Norm[lambda_alpha][beta] += N * N_R * 1 * oe.contract("ijab,ijab", 2*t2 - t2.swapaxes(2,3), dT2_dH[beta])

                            AAT_Norm[lambda_alpha][beta] += N * N_R * 4 * oe.contract("ia,ai", t1, U_H[beta][v_, o_])
                            AAT_Norm[lambda_alpha][beta] += N * N_R * 2 * oe.contract("ia,ia", t1, dT1_dH[beta])
                            AAT_Norm[lambda_alpha][beta] += N * N_R * 4 * oe.contract("ijab,bj,ia", 2*t2 - t2.swapaxes(2,3), U_H[beta][v_,o_], t1)

        if print_level > 0:
            print("Hartree-Fock AAT:")
            print(AAT_HF, "\n")
            print("Singles/Reference AAT:")
            print(AAT_S0, "\n")
            print("Reference/Singles AAT:")
            print(AAT_0S, "\n")
            print("Singles/Singles AAT:")
            print(AAT_SS, "\n")
            print("Doubles/Singles:")
            print(AAT_DS, "\n")
            print("Singles/Doubles:")
            print(AAT_SD, "\n")
            print("Doubles/Doubles:")
            print(AAT_DD, "\n")

        AAT = AAT_HF + AAT_S0 + AAT_0S + AAT_SS + AAT_DS + AAT_SD + AAT_DD + AAT_Norm

        return AAT



    def compute_CID_AATs(self, normalization='full', orbitals='non-canonical', print_level=0):
        """Compute analytic CID atomic axial tensors.

        Parameters
        ----------
        normalization : {'full', 'intermediate'}, optional
            Wavefunction normalization convention (default ``'full'``).
        orbitals : {'non-canonical', 'canonical'}, optional
            Orbital convention (default ``'non-canonical'``).
        print_level : int, optional
            Verbosity level; 0 (default) suppresses output.

        Returns
        -------
        ndarray, shape (3*natom, 3)
            CID AAT ``dI_beta / dR_alpha`` [a.u.].
        """
        # Compute T2 amplitudes and MP2 energy.
        wfn_CID = ci_wfn(self.parameters, self.wfn)
        E_CID, t2 = wfn_CID.solve_CID()

        m = self._setup_mo_basis()
        o_, v_, t_ = m.o_, m.v_, m.t_
        o = m.o
        natom, atoms = m.natom, m.atoms
        ERI, F = m.ERI, m.F
        Nuc_Gradient = self.H.molecule.nuclear_repulsion_energy_deriv1().np

        # Set up the atomic axial tensor.
        AAT = np.zeros((natom * 3, 3))

        # Setting up different components of the AATs.
        AAT_HF = np.zeros((natom * 3, 3))
        AAT_DD = np.zeros((natom * 3, 3))
        AAT_Norm = np.zeros((natom * 3, 3))

        # Compute normalization factor.
        if normalization == 'intermediate':
            N = 1
        elif normalization == 'full':
            N = 1 / np.sqrt(1 + oe.contract('ijab,ijab', t2, 2*t2 - t2.swapaxes(2,3)))

        # Set up derivative t-amplitude matrices.
        dT2_dH = []

        # Set up U-coefficient matrices for AAT calculations.
        U_H = []

        # Compute OPD and TPD matrices for use in computing the energy gradient.
        # Compute normalize amplitudes. The densities always use the full normalization, under their own name so the
        # requested N above still reaches the AAT terms.
        N_density = 1 / np.sqrt(1**2 + oe.contract('ijab,ijab->', np.conjugate(t2), 2*t2-t2.swapaxes(2,3)))
        t0_n = N_density.copy()
        t2_n = t2 * N_density

        # Build OPD.
        D_pq = np.zeros_like(F)
        D_pq[o_,o_] -= 2 * oe.contract('jkab,ikab->ij', np.conjugate(2*t2_n - t2_n.swapaxes(2,3)), t2_n)
        D_pq[v_,v_] += 2 * oe.contract('ijac,ijbc->ab', np.conjugate(2*t2_n - t2_n.swapaxes(2,3)), t2_n)
        D_pq = D_pq[t_,t_]

        # Build TPD.
        D_pqrs = np.zeros_like(ERI)
        D_pqrs[o_,o_,o_,o_] += oe.contract('klab,ijab->ijkl', np.conjugate(t2_n), (2*t2_n - t2_n.swapaxes(2,3)))
        D_pqrs[v_,v_,v_,v_] += oe.contract('ijab,ijcd->abcd', np.conjugate(t2_n), (2*t2_n - t2_n.swapaxes(2,3)))
        D_pqrs[v_,o_,o_,v_] += 2 * oe.contract('jkac,ikbc->aijb', np.conjugate(2*t2_n - t2_n.swapaxes(2,3)), 2*t2_n - t2_n.swapaxes(2,3))

        D_pqrs[v_,o_,v_,o_] -= 4 * oe.contract('jkac,ikbc->aibj', np.conjugate(t2_n), t2_n)
        D_pqrs[v_,o_,v_,o_] += 2 * oe.contract('jkac,ikcb->aibj', np.conjugate(t2_n), t2_n)
        D_pqrs[v_,o_,v_,o_] += 2 * oe.contract('jkca,ikbc->aibj', np.conjugate(t2_n), t2_n)
        D_pqrs[v_,o_,v_,o_] -= 4 * oe.contract('jkca,ikcb->aibj', np.conjugate(t2_n), t2_n)

        D_pqrs[o_,o_,v_,v_] += np.conjugate(t0_n) * (2*t2_n -t2_n.swapaxes(2,3))
        D_pqrs[v_,v_,o_,o_] += np.conjugate(2*t2_n.swapaxes(0,2).swapaxes(1,3) - t2_n.swapaxes(2,3).swapaxes(0,2).swapaxes(1,3)) * t0_n
        D_pqrs = D_pqrs[t_,t_,t_,t_]

        kernel_H = self._build_cphf_kernel(m, ORBITAL_RESPONSE['F_mag'])
        skeleton_H = self._skeleton_derivatives(m, 'F_mag')
        U_H = self._solve_cphf(m, kernel_H, skeleton_H.F, orbitals=orbitals)
        for a in range(3):
            U_h = U_H[a]

            df_dH = self._fock_derivative(m, kernel_H, U_h, skeleton_H.F[a])
            dERI_dH = self._eri_derivative(m, kernel_H, U_h)

            # Compute CISD energy gradient.
            dE_dH = oe.contract('pq,pq->', df_dH[t_,t_], D_pq) + oe.contract('pqrs,pqrs->', dERI_dH[t_,t_,t_,t_], D_pqrs)

            # Computing the HF energy gradient.
            dE_dH_HF = 2 * oe.contract('ii->', skeleton_H.F[a][o,o])
            dE_dH_tot = dE_dH + dE_dH_HF

            # Compute dT2_dR guess amplitudes.
            dt2_dH = -dE_dH * t2
            dt2_dH += oe.contract('ac,ijcb->ijab', df_dH[v_,v_], t2)
            dt2_dH += oe.contract('bc,ijac->ijab', df_dH[v_,v_], t2)
            dt2_dH -= oe.contract('ki,kjab->ijab', df_dH[o_,o_], t2)
            dt2_dH -= oe.contract('kj,ikab->ijab', df_dH[o_,o_], t2)
            dt2_dH += oe.contract('klij,klab->ijab', dERI_dH[o_,o_,o_,o_], t2)
            dt2_dH += oe.contract('abcd,ijcd->ijab', dERI_dH[v_,v_,v_,v_], t2)
            dt2_dH -= oe.contract('kbcj,ikca->ijab', dERI_dH[o_,v_,v_,o_], t2)
            dt2_dH += oe.contract('kaci,kjcb->ijab', 2.0 * dERI_dH[o_,v_,v_,o_] - dERI_dH.swapaxes(2,3)[o_,v_,v_,o_], t2)
            dt2_dH -= oe.contract('kbic,kjac->ijab', dERI_dH[o_,v_,o_,v_], t2)
            dt2_dH -= oe.contract('kaci,kjbc->ijab', dERI_dH[o_,v_,v_,o_], t2)
            dt2_dH += oe.contract('kbcj,ikac->ijab', 2.0 * dERI_dH[o_,v_,v_,o_] - dERI_dH.swapaxes(2,3)[o_,v_,v_,o_], t2)
            dt2_dH -= oe.contract('kajc,ikcb->ijab', dERI_dH[o_,v_,o_,v_], t2)
            dt2_dH /= wfn_CID.D_ijab

            # Solve for initial CISD energy gradient.
            dE_dH_proj =  oe.contract('ijab,ijab->', t2, 2.0 * dERI_dH[o_,o_,v_,v_] - dERI_dH.swapaxes(2,3)[o_,o_,v_,v_])
            dE_dH_proj += oe.contract('ijab,ijab->', dt2_dH, 2.0 * ERI[o_,o_,v_,v_] - ERI.swapaxes(2,3)[o_,o_,v_,v_])
            dt2_dH = dt2_dH.copy()

            # Start iterative procedure.
            iteration = 1
            while iteration <= self.parameters['max_iterations']:
                dE_dH_proj_old = dE_dH_proj
                dt2_dH_old = dt2_dH.copy()

                # Solving for the derivative residuals.
                dRt2_dH = dERI_dH.copy().swapaxes(0,2).swapaxes(1,3)[o_,o_,v_,v_]

                dRt2_dH -= dE_dH_proj * t2
                dRt2_dH += oe.contract('ac,ijcb->ijab', df_dH[v_,v_], t2)
                dRt2_dH += oe.contract('bc,ijac->ijab', df_dH[v_,v_], t2)
                dRt2_dH -= oe.contract('ki,kjab->ijab', df_dH[o_,o_], t2)
                dRt2_dH -= oe.contract('kj,ikab->ijab', df_dH[o_,o_], t2)
                dRt2_dH += oe.contract('klij,klab->ijab', dERI_dH[o_,o_,o_,o_], t2)
                dRt2_dH += oe.contract('abcd,ijcd->ijab', dERI_dH[v_,v_,v_,v_], t2)
                dRt2_dH -= oe.contract('kbcj,ikca->ijab', dERI_dH[o_,v_,v_,o_], t2)
                dRt2_dH += oe.contract('kaci,kjcb->ijab', 2.0 * dERI_dH[o_,v_,v_,o_] - dERI_dH.swapaxes(2,3)[o_,v_,v_,o_], t2)
                dRt2_dH -= oe.contract('kbic,kjac->ijab', dERI_dH[o_,v_,o_,v_], t2)
                dRt2_dH -= oe.contract('kaci,kjbc->ijab', dERI_dH[o_,v_,v_,o_], t2)
                dRt2_dH += oe.contract('kbcj,ikac->ijab', 2.0 * dERI_dH[o_,v_,v_,o_] - dERI_dH.swapaxes(2,3)[o_,v_,v_,o_], t2)
                dRt2_dH -= oe.contract('kajc,ikcb->ijab', dERI_dH[o_,v_,o_,v_], t2)

                dRt2_dH -= E_CID * dt2_dH
                dRt2_dH += oe.contract('ac,ijcb->ijab', F[v_,v_], dt2_dH)
                dRt2_dH += oe.contract('bc,ijac->ijab', F[v_,v_], dt2_dH)
                dRt2_dH -= oe.contract('ki,kjab->ijab', F[o_,o_], dt2_dH)
                dRt2_dH -= oe.contract('kj,ikab->ijab', F[o_,o_], dt2_dH)
                dRt2_dH += oe.contract('klij,klab->ijab', ERI[o_,o_,o_,o_], dt2_dH)
                dRt2_dH += oe.contract('abcd,ijcd->ijab', ERI[v_,v_,v_,v_], dt2_dH)
                dRt2_dH -= oe.contract('kbcj,ikca->ijab', ERI[o_,v_,v_,o_], dt2_dH)
                dRt2_dH += oe.contract('kaci,kjcb->ijab', 2.0 * ERI[o_,v_,v_,o_] - ERI.swapaxes(2,3)[o_,v_,v_,o_], dt2_dH)
                dRt2_dH -= oe.contract('kbic,kjac->ijab', ERI[o_,v_,o_,v_], dt2_dH)
                dRt2_dH -= oe.contract('kaci,kjbc->ijab', ERI[o_,v_,v_,o_], dt2_dH)
                dRt2_dH += oe.contract('kbcj,ikac->ijab', 2.0 * ERI[o_,v_,v_,o_] - ERI.swapaxes(2,3)[o_,v_,v_,o_], dt2_dH)
                dRt2_dH -= oe.contract('kajc,ikcb->ijab', ERI[o_,v_,o_,v_], dt2_dH)

                dt2_dH += dRt2_dH / wfn_CID.D_ijab

                # Perform DIIS extrapolation.
                if self.parameters['DIIS']:
                    occ = len(dt2_dH)
                    vir = len(dt2_dH[0][0])
                    dt2_dH_flat = len(np.reshape(dt2_dH, (-1)))
                    res_vec = np.reshape(dRt2_dH, (-1))
                    t_vec = np.reshape(dt2_dH, (-1))
                    if iteration == 1:
                        t_iter = np.atleast_2d(t_vec).T
                        e_iter = np.atleast_2d(res_vec).T
                    t_vec, e_iter, t_iter = solve_general_DIIS(self.parameters, res_vec, t_vec, e_iter, t_iter, iteration)
                    dt2_dH = np.reshape(t_vec, (occ, occ, vir, vir))

                # Compute new CISD energy gradient.
                dE_dH_proj =  oe.contract('ijab,ijab->', t2, 2.0 * dERI_dH[o_,o_,v_,v_] - dERI_dH.swapaxes(2,3)[o_,o_,v_,v_])
                dE_dH_proj += oe.contract('ijab,ijab->', dt2_dH, 2.0 * ERI[o_,o_,v_,v_] - ERI.swapaxes(2,3)[o_,o_,v_,v_])

                # Compute new total energy gradient.
                dE_dH_tot_proj = dE_dH_proj + dE_dH_HF

                # Compute convergence data.
                rms_dt2_dH = oe.contract('ijab,ijab->', dt2_dH_old - dt2_dH, dt2_dH_old - dt2_dH)
                rms_dt2_dH = np.sqrt(rms_dt2_dH)
                delta_dE_dH_proj = dE_dH_proj_old - dE_dH_proj

                if print_level > 0:
                    print(" %02d %20.12f %20.12f %20.12f %20.12f" % (iteration, dE_dH_proj, dE_dH_tot_proj, delta_dE_dH_proj, rms_dt2_dH))

                if iteration > 1:
                    if abs(delta_dE_dH_proj) < self.parameters['e_convergence'] and rms_dt2_dH < self.parameters['d_convergence']:
                        #print("Convergence criteria met.")
                        break
                if iteration == self.parameters['max_iterations']:
                    if abs(delta_dE_dH_proj) > self.parameters['e_convergence'] or rms_dt2_dH > self.parameters['d_convergence']:
                        print("Not converged.")
                iteration += 1

            if print_level > 0:
                print("\nMagnetic Field Perturbation Data:")
                print("Cartesian: ", a)
                print("Maximum dt2/dH: ", np.max(dt2_dH))

            dT2_dH.append(dt2_dH)
            U_H.append(U_h)

        # Delete excess variables.
        #del dERI_dH; del dt1_dH; del dt2_dH; del dRt1_dH; del dRt2_dH; del dt1_dH_old; del dt2_dH_old
        #del df_dH; del h_core; del B; del U_h; del A_mag; del G_mag
        #gc.collect()

        kernel_R = self._build_cphf_kernel(m, ORBITAL_RESPONSE['geom'])

        for N1 in atoms:
            skeleton_R = self._skeleton_derivatives(m, 'geom', atom=N1)
            S_core, ERI_core, half_S_core = skeleton_R.S, skeleton_R.ERI, skeleton_R.half_S
            U_R_atom = self._solve_cphf(m, kernel_R, skeleton_R.F, S_core, orbitals)

            for a in range(3):
                h_core = skeleton_R.h[a]
                U_R = U_R_atom[a]
                df_dR = self._fock_derivative(m, kernel_R, U_R, skeleton_R.F[a], S_core[a])
                dERI_dR = self._eri_derivative(m, kernel_R, U_R, ERI_core[a])

                # Compute CISD energy gradient.
                dE_dR = oe.contract('pq,pq->', df_dR[t_,t_], D_pq) + oe.contract('pqrs,pqrs->', dERI_dR[t_,t_,t_,t_], D_pqrs)

                # Computing the HF energy gradient.
                dE_dR_HF = 2 * oe.contract('ii->', h_core[o,o])
                dE_dR_HF += oe.contract('ijij->', 2 * ERI_core[a][o,o,o,o] - ERI_core[a].swapaxes(2,3)[o,o,o,o])
                dE_dR_HF -= 2 * oe.contract('ii,i->', S_core[a][o,o], self.wfn.eps[o])
                dE_dR_HF += Nuc_Gradient[N1][a]

                dE_dR_tot = dE_dR + dE_dR_HF

                # Compute dT2_dR guess amplitudes.
                dt2_dR = -dE_dR * t2
                dt2_dR += oe.contract('ac,ijcb->ijab', df_dR[v_,v_], t2)
                dt2_dR += oe.contract('bc,ijac->ijab', df_dR[v_,v_], t2)
                dt2_dR -= oe.contract('ki,kjab->ijab', df_dR[o_,o_], t2)
                dt2_dR -= oe.contract('kj,ikab->ijab', df_dR[o_,o_], t2)
                dt2_dR += oe.contract('klij,klab->ijab', dERI_dR[o_,o_,o_,o_], t2)
                dt2_dR += oe.contract('abcd,ijcd->ijab', dERI_dR[v_,v_,v_,v_], t2)
                dt2_dR -= oe.contract('kbcj,ikca->ijab', dERI_dR[o_,v_,v_,o_], t2)
                dt2_dR += oe.contract('kaci,kjcb->ijab', 2.0 * dERI_dR[o_,v_,v_,o_] - dERI_dR.swapaxes(2,3)[o_,v_,v_,o_], t2)
                dt2_dR -= oe.contract('kbic,kjac->ijab', dERI_dR[o_,v_,o_,v_], t2)
                dt2_dR -= oe.contract('kaci,kjbc->ijab', dERI_dR[o_,v_,v_,o_], t2)
                dt2_dR += oe.contract('kbcj,ikac->ijab', 2.0 * dERI_dR[o_,v_,v_,o_] - dERI_dR.swapaxes(2,3)[o_,v_,v_,o_], t2)
                dt2_dR -= oe.contract('kajc,ikcb->ijab', dERI_dR[o_,v_,o_,v_], t2)
                dt2_dR /= wfn_CID.D_ijab

                # Solve for initial CISD energy gradient.
                dE_dR_proj =  oe.contract('ijab,ijab->', t2, 2.0 * dERI_dR[o_,o_,v_,v_] - dERI_dR.swapaxes(2,3)[o_,o_,v_,v_])
                dE_dR_proj += oe.contract('ijab,ijab->', dt2_dR, 2.0 * ERI[o_,o_,v_,v_] - ERI.swapaxes(2,3)[o_,o_,v_,v_])
                dt2_dR = dt2_dR.copy()

                # Start iterative procedure.
                iteration = 1
                while iteration <= self.parameters['max_iterations']:
                    dE_dR_proj_old = dE_dR_proj
                    dt2_dR_old = dt2_dR.copy()

                    # Solving for the derivative residuals.
                    dRt2_dR = dERI_dR.copy().swapaxes(0,2).swapaxes(1,3)[o_,o_,v_,v_]

                    dRt2_dR -= dE_dR_proj * t2
                    dRt2_dR += oe.contract('ac,ijcb->ijab', df_dR[v_,v_], t2)
                    dRt2_dR += oe.contract('bc,ijac->ijab', df_dR[v_,v_], t2)
                    dRt2_dR -= oe.contract('ki,kjab->ijab', df_dR[o_,o_], t2)
                    dRt2_dR -= oe.contract('kj,ikab->ijab', df_dR[o_,o_], t2)
                    dRt2_dR += oe.contract('klij,klab->ijab', dERI_dR[o_,o_,o_,o_], t2)
                    dRt2_dR += oe.contract('abcd,ijcd->ijab', dERI_dR[v_,v_,v_,v_], t2)
                    dRt2_dR -= oe.contract('kbcj,ikca->ijab', dERI_dR[o_,v_,v_,o_], t2)
                    dRt2_dR += oe.contract('kaci,kjcb->ijab', 2.0 * dERI_dR[o_,v_,v_,o_] - dERI_dR.swapaxes(2,3)[o_,v_,v_,o_], t2)
                    dRt2_dR -= oe.contract('kbic,kjac->ijab', dERI_dR[o_,v_,o_,v_], t2)
                    dRt2_dR -= oe.contract('kaci,kjbc->ijab', dERI_dR[o_,v_,v_,o_], t2)
                    dRt2_dR += oe.contract('kbcj,ikac->ijab', 2.0 * dERI_dR[o_,v_,v_,o_] - dERI_dR.swapaxes(2,3)[o_,v_,v_,o_], t2)
                    dRt2_dR -= oe.contract('kajc,ikcb->ijab', dERI_dR[o_,v_,o_,v_], t2)

                    dRt2_dR -= E_CID * dt2_dR
                    dRt2_dR += oe.contract('ac,ijcb->ijab', F[v_,v_], dt2_dR)
                    dRt2_dR += oe.contract('bc,ijac->ijab', F[v_,v_], dt2_dR)
                    dRt2_dR -= oe.contract('ki,kjab->ijab', F[o_,o_], dt2_dR)
                    dRt2_dR -= oe.contract('kj,ikab->ijab', F[o_,o_], dt2_dR)
                    dRt2_dR += oe.contract('klij,klab->ijab', ERI[o_,o_,o_,o_], dt2_dR)
                    dRt2_dR += oe.contract('abcd,ijcd->ijab', ERI[v_,v_,v_,v_], dt2_dR)
                    dRt2_dR -= oe.contract('kbcj,ikca->ijab', ERI[o_,v_,v_,o_], dt2_dR)
                    dRt2_dR += oe.contract('kaci,kjcb->ijab', 2.0 * ERI[o_,v_,v_,o_] - ERI.swapaxes(2,3)[o_,v_,v_,o_], dt2_dR)
                    dRt2_dR -= oe.contract('kbic,kjac->ijab', ERI[o_,v_,o_,v_], dt2_dR)
                    dRt2_dR -= oe.contract('kaci,kjbc->ijab', ERI[o_,v_,v_,o_], dt2_dR)
                    dRt2_dR += oe.contract('kbcj,ikac->ijab', 2.0 * ERI[o_,v_,v_,o_] - ERI.swapaxes(2,3)[o_,v_,v_,o_], dt2_dR)
                    dRt2_dR -= oe.contract('kajc,ikcb->ijab', ERI[o_,v_,o_,v_], dt2_dR)

                    dt2_dR += dRt2_dR / wfn_CID.D_ijab

                    # Perform DIIS extrapolation.
                    if self.parameters['DIIS']:
                        occ = len(dt2_dR)
                        vir = len(dt2_dR[0][0])
                        dt2_dR_flat = len(np.reshape(dt2_dR, (-1)))
                        res_vec = np.reshape(dRt2_dR, (-1))
                        t_vec = np.reshape(dt2_dR, (-1))
                        if iteration == 1:
                            t_iter = np.atleast_2d(t_vec).T
                            e_iter = np.atleast_2d(res_vec).T
                        t_vec, e_iter, t_iter = solve_general_DIIS(self.parameters, res_vec, t_vec, e_iter, t_iter, iteration)
                        dt2_dR = np.reshape(t_vec, (occ, occ, vir, vir))

                    # Compute new CISD energy gradient.
                    dE_dR_proj =  oe.contract('ijab,ijab->', t2, 2.0 * dERI_dR[o_,o_,v_,v_] - dERI_dR.swapaxes(2,3)[o_,o_,v_,v_])
                    dE_dR_proj += oe.contract('ijab,ijab->', dt2_dR, 2.0 * ERI[o_,o_,v_,v_] - ERI.swapaxes(2,3)[o_,o_,v_,v_])

                    # Compute new total energy gradient.
                    dE_dR_tot_proj = dE_dR_proj + dE_dR_HF

                    # Compute convergence data.
                    rms_dt2_dR = oe.contract('ijab,ijab->', dt2_dR_old - dt2_dR, dt2_dR_old - dt2_dR)
                    rms_dt2_dR = np.sqrt(rms_dt2_dR)
                    delta_dE_dR_proj = dE_dR_proj_old - dE_dR_proj

                    if print_level > 0:
                        print(" %02d %20.12f %20.12f %20.12f %20.12f" % (iteration, dE_dR_proj, dE_dR_tot_proj, delta_dE_dR_proj, rms_dt2_dR))

                    if iteration > 1:
                        if abs(delta_dE_dR_proj) < self.parameters['e_convergence'] and rms_dt2_dR < self.parameters['d_convergence']:
                            #print("Convergence criteria met.")
                            break
                    if iteration == self.parameters['max_iterations']:
                        if abs(delta_dE_dR_proj) > self.parameters['e_convergence'] or rms_dt2_dR > self.parameters['d_convergence']:
                            print("Not converged.")
                    iteration += 1

                if print_level > 0:
                    print("\nNuclear Perturbation Data:")
                    print("Atom: ", N1)
                    print("Cartesian: ", a)
                    print("Maximum dt2/dR: ", np.max(dt2_dR))

                # Compute derivative of the normalization factor.
                N_R = - (1 / np.sqrt((1 + oe.contract('ijab,ijab', np.conjugate(t2), 2*t2 - t2.swapaxes(2,3)))**3))
                N_R *= 0.5 * (oe.contract('ijab,ijab', np.conjugate(dt2_dR), 2*t2 - t2.swapaxes(2,3)) + oe.contract('ijab,ijab', dt2_dR, np.conjugate(2*t2 - t2.swapaxes(2,3))))

                for beta in range(0,3):
                    #Setting up AAT indexing.
                    lambda_alpha = 3 * N1 + a

                    if orbitals == 'canonical':
                        # Computing the Hartree-Fock term of the AAT.
                        AAT_HF[lambda_alpha][beta] += N**2 * 2 * oe.contract("em,em", U_H[beta][v_, o], U_R[v_, o] + half_S_core[a][o, v_].T)

                        # Doubles/Doubles terms.
                        AAT_DD[lambda_alpha][beta] += N**2 * oe.contract("ijab,ijab", 2*dt2_dR - dt2_dR.swapaxes(2,3), dT2_dH[beta])

                        AAT_DD[lambda_alpha][beta] -= N**2 * 2 * oe.contract("ijab,kjab,ki", 2*dt2_dR - dt2_dR.swapaxes(2,3), t2, U_H[beta][o_, o_]) # Canonical
                        AAT_DD[lambda_alpha][beta] += N**2 * 2 * oe.contract("ijab,ijcb,ac", 2*dt2_dR - dt2_dR.swapaxes(2,3), t2, U_H[beta][v_, v_]) # Canonical

                        AAT_DD[lambda_alpha][beta] -= N**2 * 2 * oe.contract("klcd,mlcd,mk", 2*dT2_dH[beta] - dT2_dH[beta].swapaxes(2,3), t2, U_R[o_, o_] + half_S_core[a][o_, o_].T)
                        AAT_DD[lambda_alpha][beta] += N**2 * 2 * oe.contract("klcd,kled,ce", 2*dT2_dH[beta] - dT2_dH[beta].swapaxes(2,3), t2, U_R[v_, v_] + half_S_core[a][v_, v_].T)

                        AAT_DD[lambda_alpha][beta] += N**2 * 2 * oe.contract("ijab,kjab,km,im", t2, 2*t2 - t2.swapaxes(2,3), U_H[beta][o_, o], U_R[o_, o] + half_S_core[a][o, o_].T)
                        AAT_DD[lambda_alpha][beta] += N**2 * 2 * oe.contract("ijab,ijcb,ec,ea", t2, 2*t2 - t2.swapaxes(2,3), U_H[beta][v_, v_], U_R[v_, v_] + half_S_core[a][v_, v_].T) # Canonical
                        AAT_DD[lambda_alpha][beta] += N**2 * 2 * oe.contract("ijab,ijab,em,em", t2, 2*t2 - t2.swapaxes(2,3), U_H[beta][v_, o], U_R[v_, o] + half_S_core[a][o, v_].T)
                        AAT_DD[lambda_alpha][beta] -= N**2 * 2 * oe.contract("ijab,imab,ej,em", t2, 2*t2 - t2.swapaxes(2,3), U_H[beta][v_, o_], U_R[v_, o_] + half_S_core[a][o_, v_].T)
                        AAT_DD[lambda_alpha][beta] -= N**2 * 2 * oe.contract("ijab,ijae,bm,em", t2, 2*t2 - t2.swapaxes(2,3), U_H[beta][v_, o], U_R[v_, o] + half_S_core[a][o, v_].T)

                        # Adding terms for full normalization. 
                        if normalization == 'full':
                            AAT_Norm[lambda_alpha][beta] -= N * N_R * 2 * oe.contract("ijab,kjab,ki", 2*t2 - t2.swapaxes(2,3), t2, U_H[beta][o_, o_]) # Canonical
                            AAT_Norm[lambda_alpha][beta] += N * N_R * 2 * oe.contract("ijab,ijcb,ac", 2*t2 - t2.swapaxes(2,3), t2, U_H[beta][v_, v_]) # Canonical
                            AAT_Norm[lambda_alpha][beta] += N * N_R * 1 * oe.contract("ijab,ijab", 2*t2 - t2.swapaxes(2,3), dT2_dH[beta])

                    if orbitals == 'non-canonical':
                        # Computing the Hartree-Fock term of the AAT.
                        AAT_HF[lambda_alpha][beta] += N**2 * 2 * oe.contract("em,em", U_H[beta][v_, o], U_R[v_, o] + half_S_core[a][o, v_].T)

                        # Doubles/Doubles terms.
                        AAT_DD[lambda_alpha][beta] += N**2 * oe.contract("ijab,ijab", 2*dt2_dR - dt2_dR.swapaxes(2,3), dT2_dH[beta])

                        AAT_DD[lambda_alpha][beta] -= N**2 * 2 * oe.contract("ijab,kjab,ki", 2*dT2_dH[beta] - dT2_dH[beta].swapaxes(2,3), t2, U_R[o_, o_] + half_S_core[a][o_, o_].T)
                        AAT_DD[lambda_alpha][beta] += N**2 * 2 * oe.contract("ijab,ijcb,ac", 2*dT2_dH[beta] - dT2_dH[beta].swapaxes(2,3), t2, U_R[v_, v_] + half_S_core[a][v_, v_].T)

                        AAT_DD[lambda_alpha][beta] += N**2 * 2 * oe.contract("ijab,kjab,km,im", t2, 2*t2 - t2.swapaxes(2,3), U_H[beta][o_, o], U_R[o_, o] + half_S_core[a][o, o_].T)
                        AAT_DD[lambda_alpha][beta] += N**2 * 2 * oe.contract("ijab,ijab,em,em", t2, 2*t2 - t2.swapaxes(2,3), U_H[beta][v_, o], U_R[v_, o] + half_S_core[a][o, v_].T)
                        AAT_DD[lambda_alpha][beta] -= N**2 * 2 * oe.contract("ijab,imab,ej,em", t2, 2*t2 - t2.swapaxes(2,3), U_H[beta][v_, o_], U_R[v_, o_] + half_S_core[a][o_, v_].T)
                        AAT_DD[lambda_alpha][beta] -= N**2 * 2 * oe.contract("ijab,ijae,bm,em", t2, 2*t2 - t2.swapaxes(2,3), U_H[beta][v_, o], U_R[v_, o] + half_S_core[a][o, v_].T)

                        # Adding terms for full normalization. 
                        if normalization == 'full':
                            AAT_Norm[lambda_alpha][beta] += N * N_R * 1 * oe.contract("ijab,ijab", 2*t2 - t2.swapaxes(2,3), dT2_dH[beta])

        if print_level > 0:
            print("Hartree-Fock AAT:")
            print(AAT_HF, "\n")
            print("Doubles/Doubles:")
            print(AAT_DD, "\n")

        AAT = AAT_HF + AAT_DD + AAT_Norm

        return AAT



    def compute_RHF_DO_AATs(self, orbitals='non-canonical'):
        """Compute analytic RHF AATs using the distributed-origin gauge.

        Parameters
        ----------
        orbitals : {'non-canonical', 'canonical'}, optional
            Orbital convention (default ``'non-canonical'``).

        Returns
        -------
        ndarray, shape (3*natom, 3)
            Distributed-origin RHF AAT ``dI_beta / dR_alpha`` [a.u.].
        """
        m = self._setup_mo_basis()
        v_ = m.v_
        o = m.o
        natom, atoms = m.natom, m.atoms
        Nuc_Gradient = self.H.molecule.nuclear_repulsion_energy_deriv1().np

        # Set up the Hessian.
        Hessian = np.zeros((natom * 3, natom * 3))

        # Set up the atomic axial tensor.
        AAT = np.zeros((natom * 3, 3))

        kernel_R = self._build_cphf_kernel(m, ORBITAL_RESPONSE['geom'])
        U_R, half_S = [], []
        for N1 in atoms:
            skeleton_R = self._skeleton_derivatives(m, 'geom', atom=N1)
            U_R.extend(self._solve_cphf(m, kernel_R, skeleton_R.F, skeleton_R.S, orbitals))
            half_S.extend(skeleton_R.half_S)

        # The magnetic response with the gauge origin on each atom: U_H[A][beta].
        kernel_H = self._build_cphf_kernel(m, ORBITAL_RESPONSE['F_mag'])
        geom_bohr = np.array(self.H.molecule.geometry().np)
        U_H = [self._solve_cphf(m, kernel_H, self._skeleton_derivatives(m, 'F_mag', origin=geom_bohr[A]).F,
                                orbitals=orbitals)
               for A in range(natom)]

        # Setting up the AATs.
        AAT_HF = np.zeros((natom * 3, 3))

        # Compute AATs using atom-centered magnetic field solutions.
        for lambda_alpha in range(3 * natom):
            A = lambda_alpha // 3  # atom index for this row
            for beta in range(3):
                # Use U_H[A][beta] — the CPHF solution with origin at atom A.
                AAT_HF[lambda_alpha][beta] += 2 * oe.contract("em,em", U_H[A][beta][v_, o], U_R[lambda_alpha][v_, o] + half_S[lambda_alpha][o, v_].T)

        AAT = AAT_HF

        return AAT








