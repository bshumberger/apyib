"""This script contains a set of functions for analytic evaluation of the atomic polar tensors."""

import numpy as np
import opt_einsum as oe
from apyib.analytic_base import AnalyticDerivative
from apyib.perturbations import ORBITAL_RESPONSE


class analytic_derivative(AnalyticDerivative):
    """Analytic RHF atomic polar tensors in the length gauge (velocity gauge: analytic_tensors.AnalyticTensor)."""



    def compute_RHF_APTs_LG(self, orbitals='non-canonical'):
        """Compute analytic RHF atomic polar tensors in the length gauge.

        Parameters
        ----------
        orbitals : {'non-canonical', 'canonical'}, optional
            Orbital convention (default ``'non-canonical'``).

        Returns
        -------
        APT : ndarray, shape (3*natom, 3)
            Atomic polar tensor ``dmu_beta / dR_alpha`` [e].
        """
        m = self._setup_mo_basis()
        C = m.C
        o = m.o
        natom, atoms = m.natom, m.atoms
        ERI, F, mints = m.ERI, m.F, m.mints

        APT = np.zeros((natom * 3, 3))

        # Electric-field response, from dH/dE = -mu.
        kernel_E = self._build_cphf_kernel(m, ORBITAL_RESPONSE['F_el'])
        dH_dE = self._skeleton_derivatives(m, 'F_el').F
        U_E = self._solve_cphf(m, kernel_E, dH_dE, orbitals=orbitals)

        for N1 in atoms:
            skeleton_R = self._skeleton_derivatives(m, 'geom', atom=N1)
            dipole_derivative = mints.ao_elec_dip_deriv1(N1)

            for a in range(3):
                F_R, S_R = skeleton_R.F[a], skeleton_R.S[a]
                lambda_alpha = 3 * N1 + a
                for beta in range(3):
                    # Skeleton mixed derivative d2H/dR dE = -d mu/dR.
                    dH_dE_dR = -oe.contract('mp,mn,nq->pq', C, dipole_derivative[a + 3 * beta].np, C)

                    # d2E/dR dE: the skeleton mixed derivative plus the electric-field response (U_E) coupled to the
                    # nuclear skeleton derivatives F_R and S_R.
                    d2E = 2 * oe.contract('ii->', dH_dE_dR[o, o])
                    d2E += 2 * oe.contract('pi,pi->', U_E[beta][:, o], F_R[:, o] + F_R[o, :].T)
                    d2E -= 2 * oe.contract('pi,pj,ij->', U_E[beta][:, o], S_R[:, o], F[o, o])
                    d2E -= 2 * oe.contract('pj,ip,ij->', U_E[beta][:, o], S_R[o, :], F[o, o])
                    d2E -= 2 * oe.contract('ij,ij->', S_R[o, o], dH_dE[beta][o, o])
                    d2E -= 2 * oe.contract('ij,ki,kj->', S_R[o, o], U_E[beta][o, o], F[o, o])
                    d2E -= 2 * oe.contract('ij,kj,ik->', S_R[o, o], U_E[beta][o, o], F[o, o])
                    d2E -= 2 * oe.contract('ij,pk,ipjk->', S_R[o, o], U_E[beta][:, o],
                                           2 * ERI[o, :, o, o] + 2 * ERI[o, o, o, :].swapaxes(1, 3)
                                           - ERI[o, :, o, o].swapaxes(2, 3)
                                           - ERI[o, o, :, o].swapaxes(1, 2).swapaxes(2, 3))
                    # The electronic APT is d mu_beta/dR = -d2E/(dR dE_beta).
                    APT[lambda_alpha][beta] = -d2E

        geom, mass, elem, Z, uniq = self.H.molecule.to_arrays()
        N = np.zeros((3 * natom, 3))
        delta_ab = np.eye(3)
        for lambd_alpha in range(3 * natom):
            alpha = lambd_alpha % 3
            lambd = lambd_alpha // 3
            for beta in range(3):
                N[lambd_alpha][beta] += Z[lambd] * delta_ab[alpha, beta]

        return APT + N
