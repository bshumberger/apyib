"""Contains the analytic atomic tensors built from nuclear displacements paired with a field (AATs, VG APTs)."""

import numpy as np
import opt_einsum as oe
from apyib.analytic_base import AnalyticDerivative
from apyib.perturbations import ORBITAL_RESPONSE
from apyib.mp2_wfn import mp2_wfn

GAUGES = ('common-origin', 'distributed-origin')
METHODS = ('RHF', 'MP2')


class AnalyticTensor(AnalyticDerivative):
    """An atomic tensor computed analytically from the orbital responses to nuclear displacements and a field.

    Attributes
    ----------
    perturbation : FieldPerturbation
        The field paired with the nuclear displacements (perturbations.MAGNETIC_FIELD or
        perturbations.VECTOR_POTENTIAL); it fixes the field operator, the overlap prefactor, and the nuclear term.

    Notes
    -----
    The analytic counterpart of fin_diff_tensors.FiniteDifferenceTensor. The electronic part of element
    (lambda alpha, beta) is overlap_prefactor times the imaginary part of < dPsi/dR_lambda alpha | dPsi/dF_beta >
    (lgoi_hf_vcd/theory.tex, lines 51 and 117), here evaluated from the CPHF responses instead of displaced
    wavefunctions. RHF and MP2 are available; CID and CISD remain in analytic_aats and analytic_apts.

    For MP2 the doubles amplitudes respond to each perturbation through the derivative integrals and Fock matrix
    (dt2 = [d<ab|ij> + df_vv t2 - df_oo t2] / D_ijab). The canonical and non-canonical term lists are kept separate:
    for a field, the non-canonical solver sets the occupied-occupied and virtual-virtual blocks of U_F to zero, and
    the non-canonical list omits the terms that would multiply them.
    """
    def __init__(self, parameters, perturbation):
        """Run the reference SCF and store the field.

        Parameters
        ----------
        parameters : dict
            Calculation parameters.
        perturbation : FieldPerturbation
            The field paired with the nuclear displacements.
        """
        super().__init__(parameters)
        self.perturbation = perturbation



    def compute_tensor(self, normalization='full', orbitals='non-canonical', gauge='common-origin'):
        """Compute the whole tensor, electronic and nuclear parts separately.

        Parameters
        ----------
        normalization : {'full', 'intermediate'}, optional
            Wavefunction normalization convention (default 'full'). RHF is normalized either way; MP2 is
            normalized to one with 'full' and has a unit reference coefficient with 'intermediate'.
        orbitals : {'non-canonical', 'canonical'}, optional
            Orbital convention (default 'non-canonical').
        gauge : {'common-origin', 'distributed-origin'}, optional
            Origin of the magnetic dipole (default 'common-origin', the coordinate origin). 'distributed-origin' puts
            the origin of row lambda alpha on atom lambda (Stephens, J. Phys. Chem. 91, 1712 (1987), Eq. 31); only
            the magnetic field has an origin.

        Returns
        -------
        electronic : ndarray, shape (3 * natom, 3)
            Electronic part.
        nuclear : ndarray, shape (3 * natom, 3)
            Nuclear part. The full tensor is electronic + nuclear.

        Notes
        -----
        In the distributed origin the nuclear part is zero: each atom's position is measured from its own origin.
        """
        method = self.parameters['method']
        if method not in METHODS:
            raise NotImplementedError(f"AnalyticTensor supports {METHODS}; for {method} use analytic_aats or "
                                      f"analytic_apts.")
        if normalization not in ('full', 'intermediate'):
            raise ValueError(f"Unknown normalization '{normalization}'; choose 'full' or 'intermediate'.")
        if gauge not in GAUGES:
            raise ValueError(f"Unknown gauge '{gauge}'; choose from {GAUGES}.")
        field_key = self.perturbation.field_key
        if gauge == 'distributed-origin' and field_key != 'F_mag':
            raise ValueError(f"The {self.perturbation.name} has no gauge origin, so it has no distributed-origin form.")

        m = self._setup_mo_basis()
        geom = np.array(self.H.molecule.geometry().np)
        Z = np.array([self.H.molecule.Z(atom) for atom in m.atoms])

        # MP2 doubles amplitudes, their denominators, and the normalization; RHF has no amplitudes and N = 1.
        mp2 = None
        N = 1
        if method == 'MP2':
            wfn_MP2 = mp2_wfn(self.parameters, self.wfn)
            _, t2 = wfn_MP2.solve_MP2()
            mp2 = (t2, wfn_MP2.D_ijab)
            if normalization == 'full':
                N = 1 / np.sqrt(1 + oe.contract('ijab,ijab', t2, 2 * t2 - t2.swapaxes(2, 3)))

        kernel_R = self._build_cphf_kernel(m, ORBITAL_RESPONSE['geom'])
        kernel_F = self._build_cphf_kernel(m, ORBITAL_RESPONSE[field_key])
        if gauge == 'common-origin':
            field_response = self._field_response(m, kernel_F, orbitals, mp2)

        # One atom at a time, so the skeleton two-electron derivatives of only one atom are held. In the distributed
        # origin the field response is rebuilt with the origin on this atom, for this atom's rows only.
        electronic = np.zeros((3 * m.natom, 3))
        for atom in m.atoms:
            if gauge == 'distributed-origin':
                field_response = self._field_response(m, kernel_F, orbitals, mp2, origin=geom[atom])
            U_F, dT2_dF = field_response
            skeleton_R = self._skeleton_derivatives(m, 'geom', atom=atom)
            U_R_atom = self._solve_cphf(m, kernel_R, skeleton_R.F, skeleton_R.S, orbitals)
            for alpha in range(3):
                lambda_alpha = 3 * atom + alpha
                U_R, half_S = U_R_atom[alpha], skeleton_R.half_S[alpha]
                if mp2 is not None:
                    df_dR = self._fock_derivative(m, kernel_R, U_R, skeleton_R.F[alpha], skeleton_R.S[alpha])
                    dERI_dR = self._eri_derivative(m, kernel_R, U_R, skeleton_R.ERI[alpha])
                    dt2_dR = self._mp2_amplitude_response(m, mp2, df_dR, dERI_dR[m.o_, m.o_, m.v_, m.v_])
                    dN_dR = self._mp2_normalization_derivative(t2, dt2_dR)
                for beta in range(3):
                    element = N**2 * self._reference_overlap(m, U_F[beta], U_R, half_S)
                    if mp2 is not None:
                        element += self._mp2_overlap(m, orbitals, normalization, N, t2, U_F[beta], dT2_dF[beta],
                                                     U_R, half_S, dt2_dR, dN_dR)
                    electronic[lambda_alpha, beta] = element
        electronic *= self.perturbation.overlap_prefactor

        if gauge == 'common-origin':
            nuclear = self.perturbation.compute_nuclear_term(geom, Z)
        else:
            nuclear = np.zeros((3 * m.natom, 3))
        return electronic, nuclear



    def _field_response(self, m, kernel_F, orbitals, mp2, origin=None):
        """Return the orbital response to the field and, for MP2, the doubles amplitude response.

        Parameters
        ----------
        m : MOBasis
            MO basis bookkeeping from _setup_mo_basis.
        kernel_F : ndarray
            Orbital Hessian for the field.
        orbitals : {'non-canonical', 'canonical'}
            Orbital convention.
        mp2 : tuple of ndarray or None
            MP2 doubles amplitudes t2 and denominators D_ijab; None for RHF.
        origin : ndarray, shape (3,), optional
            Magnetic gauge origin (bohr); the coordinate origin if omitted.

        Returns
        -------
        U_F : list of ndarray
            Orbital response for each field direction beta.
        dT2_dF : list of ndarray or None
            dt2/dF_beta for each direction; None for RHF.
        """
        field_key = self.perturbation.field_key
        skeleton_F = self._skeleton_derivatives(m, field_key, origin=origin)
        U_F = self._solve_cphf(m, kernel_F, skeleton_F.F, orbitals=orbitals)
        if mp2 is None:
            return U_F, None
        dT2_dF = []
        for beta in range(3):
            df_dF = self._fock_derivative(m, kernel_F, U_F[beta], skeleton_F.F[beta])
            dERI_dF = self._eri_derivative(m, kernel_F, U_F[beta])
            # <ab|ij>, not <ij|ab>: for an imaginary field the two are complex conjugates.
            dT2_dF.append(self._mp2_amplitude_response(m, mp2, df_dF,
                                                       dERI_dF.swapaxes(0, 2).swapaxes(1, 3)[m.o_, m.o_, m.v_, m.v_]))
        return U_F, dT2_dF



    @staticmethod
    def _mp2_amplitude_response(m, mp2, df, dERI_ijab):
        """Return dt2 = [d<ij|ab> + df_vv t2 - df_oo t2] / D_ijab for one perturbation.

        Parameters
        ----------
        m : MOBasis
            MO basis bookkeeping.
        mp2 : tuple of ndarray
            MP2 doubles amplitudes t2 and denominators D_ijab.
        df : ndarray
            Derivative of the Fock matrix, MO basis.
        dERI_ijab : ndarray
            Derivative two-electron integrals in the occupied-occupied-virtual-virtual block, in the orientation the
            perturbation needs.

        Returns
        -------
        ndarray
            Derivative of the doubles amplitudes.
        """
        o_, v_ = m.o_, m.v_
        t2, D_ijab = mp2
        dt2 = dERI_ijab.copy()
        dt2 += oe.contract('ac,ijcb->ijab', df[v_, v_], t2)
        dt2 += oe.contract('bc,ijac->ijab', df[v_, v_], t2)
        dt2 -= oe.contract('ki,kjab->ijab', df[o_, o_], t2)
        dt2 -= oe.contract('kj,ikab->ijab', df[o_, o_], t2)
        return dt2 / D_ijab



    @staticmethod
    def _mp2_normalization_derivative(t2, dt2_dR):
        """Return dN/dR for the full normalization N = 1 / sqrt(1 + <t2|2 t2 - t2~>)."""
        t2_tilde = 2 * t2 - t2.swapaxes(2, 3)
        dN = -(1 / np.sqrt((1 + oe.contract('ijab,ijab', np.conjugate(t2), t2_tilde))**3))
        dN *= 0.5 * (oe.contract('ijab,ijab', np.conjugate(dt2_dR), t2_tilde)
                     + oe.contract('ijab,ijab', dt2_dR, np.conjugate(t2_tilde)))
        return dN



    @staticmethod
    def _reference_overlap(m, U_F, U_R, half_S):
        """Return Im <dPhi/dR|dPhi/dF> for the reference determinant.

        Parameters
        ----------
        m : MOBasis
            MO basis bookkeeping.
        U_F : ndarray
            Orbital response to one field direction.
        U_R : ndarray
            Orbital response to one nuclear displacement.
        half_S : ndarray
            Half-derivative overlap <p|d q/dR> for that displacement.

        Returns
        -------
        float
            2 sum_em u^F_em (U^R_em + <m|d e/dR>), the 2 from the two spins.
        """
        o, v_ = m.o, m.v_
        return 2 * oe.contract('em,em', U_F[v_, o], U_R[v_, o] + half_S[o, v_].T)



    @staticmethod
    def _mp2_overlap(m, orbitals, normalization, N, t2, U_F, dt2_dF, U_R, half_S, dt2_dR, dN_dR):
        """Return the doubles and normalization contributions to Im <dPsi/dR|dPsi/dF> for MP2.

        Parameters
        ----------
        m : MOBasis
            MO basis bookkeeping.
        orbitals : {'non-canonical', 'canonical'}
            Orbital convention; selects the term list.
        normalization : {'full', 'intermediate'}
            Normalization convention; the normalization terms enter only for 'full'.
        N : float
            Normalization of the MP2 wavefunction.
        t2 : ndarray
            MP2 doubles amplitudes.
        U_F, dt2_dF : ndarray
            Orbital and amplitude responses to one field direction.
        U_R, half_S, dt2_dR : ndarray
            Orbital response, half-derivative overlap, and amplitude response for one nuclear displacement.
        dN_dR : float
            Derivative of the normalization for that displacement.

        Returns
        -------
        float
            Doubles-doubles terms (two through four) plus the normalization terms.

        Notes
        -----
        For a field, the non-canonical solver sets U_F[o, o] and U_F[v, v] to zero, and the non-canonical list
        omits the terms that would multiply them.
        """
        o_, v_, o = m.o_, m.v_, m.o
        t2_tilde = 2 * t2 - t2.swapaxes(2, 3)
        dt2_dR_tilde = 2 * dt2_dR - dt2_dR.swapaxes(2, 3)
        dt2_dF_tilde = 2 * dt2_dF - dt2_dF.swapaxes(2, 3)
        U_R_half_S = U_R + half_S.T
        doubles = N**2 * oe.contract('ijab,ijab', dt2_dR_tilde, dt2_dF)
        norm = 0.0

        if orbitals == 'canonical':
            doubles -= N**2 * 2.0 * oe.contract('ijab,kjab,ki', dt2_dR_tilde, t2, U_F[o_, o_])
            doubles += N**2 * 2.0 * oe.contract('ijab,ijcb,ac', dt2_dR_tilde, t2, U_F[v_, v_])

            doubles -= N**2 * 2.0 * oe.contract('klcd,mlcd,mk', dt2_dF_tilde, t2, U_R_half_S[o_, o_])
            doubles += N**2 * 2.0 * oe.contract('klcd,kled,ce', dt2_dF_tilde, t2, U_R_half_S[v_, v_])

            doubles += N**2 * 2.0 * oe.contract('ijab,kjab,km,im', t2, t2_tilde, U_F[o_, o], U_R_half_S[o_, o])
            doubles += N**2 * 2.0 * oe.contract('ijab,ijcb,ec,ea', t2, t2_tilde, U_F[v_, v_], U_R_half_S[v_, v_])
            doubles += N**2 * 2.0 * oe.contract('ijab,ijab,em,em', t2, t2_tilde, U_F[v_, o], U_R_half_S[v_, o])
            doubles -= N**2 * 2.0 * oe.contract('ijab,imab,ej,em', t2, t2_tilde, U_F[v_, o_], U_R_half_S[v_, o_])
            doubles -= N**2 * 2.0 * oe.contract('ijab,ijae,bm,em', t2, t2_tilde, U_F[v_, o], U_R_half_S[v_, o])

            if normalization == 'full':
                norm -= N * dN_dR * 2.0 * oe.contract('ijab,kjab,ki', t2_tilde, t2, U_F[o_, o_])
                norm += N * dN_dR * 2.0 * oe.contract('ijab,ijcb,ac', t2_tilde, t2, U_F[v_, v_])
                norm += N * dN_dR * 1.0 * oe.contract('ijab,ijab', t2_tilde, dt2_dF)

        if orbitals == 'non-canonical':
            doubles -= N**2 * 2.0 * oe.contract('ijab,kjab,ki', dt2_dF_tilde, t2, U_R_half_S[o_, o_])
            doubles += N**2 * 2.0 * oe.contract('ijab,ijcb,ac', dt2_dF_tilde, t2, U_R_half_S[v_, v_])

            doubles += N**2 * 2.0 * oe.contract('ijab,kjab,km,im', t2, t2_tilde, U_F[o_, o], U_R_half_S[o_, o])
            doubles += N**2 * 2.0 * oe.contract('ijab,ijab,em,em', t2, t2_tilde, U_F[v_, o], U_R_half_S[v_, o])
            doubles -= N**2 * 2.0 * oe.contract('ijab,imab,ej,em', t2, t2_tilde, U_F[v_, o_], U_R_half_S[v_, o_])
            doubles -= N**2 * 2.0 * oe.contract('ijab,ijae,bm,em', t2, t2_tilde, U_F[v_, o], U_R_half_S[v_, o])

            if normalization == 'full':
                norm += N * dN_dR * 1.0 * oe.contract('ijab,ijab', t2_tilde, dt2_dF)

        return doubles + norm
