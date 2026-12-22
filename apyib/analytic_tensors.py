"""Contains the analytic atomic tensors built from nuclear displacements paired with a field (AATs, VG APTs)."""

from dataclasses import dataclass
import numpy as np
import opt_einsum as oe
from apyib.analytic_base import AnalyticDerivative
from apyib.perturbations import ORBITAL_RESPONSE
from apyib.mp2_wfn import mp2_wfn
from apyib.ci_wfn import ci_wfn
from apyib.utils import solve_general_DIIS

GAUGES = ('common-origin', 'distributed-origin')
METHODS = ('RHF', 'MP2', 'CID')


@dataclass
class CorrelatedReference:
    """The unperturbed correlated wavefunction the amplitude responses are built from.

    Attributes
    ----------
    method : str
        'MP2' or 'CID'.
    t2 : ndarray
        Doubles amplitudes, intermediate normalization.
    D_ijab : ndarray
        Orbital-energy denominators.
    N : float
        Normalization of the wavefunction in the requested convention (1 for 'intermediate').
    energy : float
        Correlation energy (CID only; enters the CID amplitude equations).
    D_pq, D_pqrs : ndarray
        One- and two-particle densities (CID only; they give the starting guess of each amplitude response).
    """
    method: str
    t2: np.ndarray
    D_ijab: np.ndarray
    N: float
    energy: float = None
    D_pq: np.ndarray = None
    D_pqrs: np.ndarray = None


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
    wavefunctions. RHF, MP2, and CID are available; CISD remains in analytic_aats and analytic_apts.

    The overlap is a sum of blocks, one per pair of excitation levels: the reference determinant, doubles-doubles,
    and the normalization terms. MP2 and CID share every block and differ only in how the doubles amplitudes respond
    to a perturbation: MP2 directly, CID by solving the derivative CID equations. Each block keeps separate canonical
    and non-canonical term lists: for a field, the non-canonical solver sets the occupied-occupied and
    virtual-virtual blocks of U_F to zero, and the non-canonical lists omit the terms that would multiply them.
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
            Wavefunction normalization convention (default 'full'). RHF is normalized either way; a correlated
            wavefunction is normalized to one with 'full' and has a unit reference coefficient with 'intermediate'.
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
        correlated = self._correlated_reference(m, method, normalization)
        N = 1 if correlated is None else correlated.N

        kernel_R = self._build_cphf_kernel(m, ORBITAL_RESPONSE['geom'])
        kernel_F = self._build_cphf_kernel(m, ORBITAL_RESPONSE[field_key])
        if gauge == 'common-origin':
            field_response = self._field_response(m, kernel_F, orbitals, correlated)

        # One atom at a time, so the skeleton two-electron derivatives of only one atom are held. In the distributed
        # origin the field response is rebuilt with the origin on this atom, for this atom's rows only.
        electronic = np.zeros((3 * m.natom, 3))
        for atom in m.atoms:
            if gauge == 'distributed-origin':
                field_response = self._field_response(m, kernel_F, orbitals, correlated, origin=geom[atom])
            U_F, dT2_dF = field_response
            skeleton_R = self._skeleton_derivatives(m, 'geom', atom=atom)
            U_R_atom = self._solve_cphf(m, kernel_R, skeleton_R.F, skeleton_R.S, orbitals)
            for alpha in range(3):
                lambda_alpha = 3 * atom + alpha
                U_R, half_S = U_R_atom[alpha], skeleton_R.half_S[alpha]
                if correlated is not None:
                    df_dR = self._fock_derivative(m, kernel_R, U_R, skeleton_R.F[alpha], skeleton_R.S[alpha])
                    dERI_dR = self._eri_derivative(m, kernel_R, U_R, skeleton_R.ERI[alpha])
                    dt2_dR = self._amplitude_response(m, correlated, df_dR, dERI_dR)
                    dN_dR = self._normalization_derivative(correlated.t2, dt2_dR)
                for beta in range(3):
                    element = N**2 * self._reference_overlap(m, U_F[beta], U_R, half_S)
                    if correlated is not None:
                        t2 = correlated.t2
                        element += self._doubles_doubles_overlap(m, orbitals, N, t2, U_F[beta], dT2_dF[beta], U_R,
                                                                 half_S, dt2_dR)
                        if normalization == 'full':
                            element += self._doubles_normalization_overlap(m, orbitals, N, dN_dR, t2, U_F[beta],
                                                                           dT2_dF[beta])
                    electronic[lambda_alpha, beta] = element
        electronic *= self.perturbation.overlap_prefactor

        if gauge == 'common-origin':
            nuclear = self.perturbation.compute_nuclear_term(geom, Z)
        else:
            nuclear = np.zeros((3 * m.natom, 3))
        return electronic, nuclear



    def _correlated_reference(self, m, method, normalization):
        """Return the unperturbed correlated wavefunction, or None for RHF.

        Parameters
        ----------
        m : MOBasis
            MO basis bookkeeping from _setup_mo_basis.
        method : str
            One of METHODS.
        normalization : {'full', 'intermediate'}
            Normalization convention for N.

        Returns
        -------
        CorrelatedReference or None
        """
        if method == 'RHF':
            return None
        if method == 'MP2':
            wfn_MP2 = mp2_wfn(self.parameters, self.wfn)
            _, t2 = wfn_MP2.solve_MP2()
            reference = CorrelatedReference(method, t2, wfn_MP2.D_ijab, N=1)
        else:
            wfn_CID = ci_wfn(self.parameters, self.wfn)
            E_CID, t2 = wfn_CID.solve_CID()
            D_pq, D_pqrs = self._cid_densities(m, t2)
            reference = CorrelatedReference(method, t2, wfn_CID.D_ijab, N=1, energy=E_CID, D_pq=D_pq, D_pqrs=D_pqrs)
        if normalization == 'full':
            reference.N = 1 / np.sqrt(1 + oe.contract('ijab,ijab', t2, 2 * t2 - t2.swapaxes(2, 3)))
        return reference



    def _field_response(self, m, kernel_F, orbitals, correlated, origin=None):
        """Return the orbital response to the field and, for a correlated wavefunction, the doubles response.

        Parameters
        ----------
        m : MOBasis
            MO basis bookkeeping from _setup_mo_basis.
        kernel_F : ndarray
            Orbital Hessian for the field.
        orbitals : {'non-canonical', 'canonical'}
            Orbital convention.
        correlated : CorrelatedReference or None
            Unperturbed correlated wavefunction; None for RHF.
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
        if correlated is None:
            return U_F, None
        dT2_dF = []
        for beta in range(3):
            df_dF = self._fock_derivative(m, kernel_F, U_F[beta], skeleton_F.F[beta])
            dERI_dF = self._eri_derivative(m, kernel_F, U_F[beta])
            dT2_dF.append(self._amplitude_response(m, correlated, df_dF, dERI_dF))
        return U_F, dT2_dF



    def _amplitude_response(self, m, correlated, df, dERI):
        """Return the derivative of the doubles amplitudes for one perturbation.

        Parameters
        ----------
        m : MOBasis
            MO basis bookkeeping.
        correlated : CorrelatedReference
            Unperturbed correlated wavefunction.
        df : ndarray
            Derivative of the Fock matrix, MO basis.
        dERI : ndarray
            Derivative two-electron integrals, MO basis.

        Returns
        -------
        ndarray
            dt2 for the perturbation.

        Notes
        -----
        The driver is d<ab|ij>, not d<ij|ab>: for an imaginary perturbation the two are complex conjugates. For a real
        one they are equal.
        """
        o_, v_ = m.o_, m.v_
        dERI_abij = dERI.swapaxes(0, 2).swapaxes(1, 3)[o_, o_, v_, v_]
        if correlated.method == 'MP2':
            # dt2 = [d<ab|ij> + df_vv t2 - df_oo t2] / D_ijab.
            t2 = correlated.t2
            dt2 = dERI_abij.copy()
            dt2 += oe.contract('ac,ijcb->ijab', df[v_, v_], t2)
            dt2 += oe.contract('bc,ijac->ijab', df[v_, v_], t2)
            dt2 -= oe.contract('ki,kjab->ijab', df[o_, o_], t2)
            dt2 -= oe.contract('kj,ikab->ijab', df[o_, o_], t2)
            return dt2 / correlated.D_ijab
        return self._cid_amplitude_response(m, correlated, df, dERI, dERI_abij)



    def _cid_amplitude_response(self, m, correlated, df, dERI, dERI_abij):
        """Solve the derivative CID equations for dt2.

        Parameters
        ----------
        m : MOBasis
            MO basis bookkeeping.
        correlated : CorrelatedReference
            Unperturbed CID wavefunction.
        df : ndarray
            Derivative of the Fock matrix, MO basis.
        dERI : ndarray
            Derivative two-electron integrals, MO basis.
        dERI_abij : ndarray
            The d<ab|ij> block of dERI, the driver of the equations.

        Returns
        -------
        ndarray
            dt2, converged to parameters['e_convergence'] in the projected energy derivative and
            parameters['d_convergence'] in dt2.

        Notes
        -----
        Differentiating the CID residual gives a linear equation for dt2: d<ab|ij> - dE t2 + (dH t2) - E dt2 + (H dt2)
        = 0, with dE the projected energy derivative. Each cycle adds the residual divided by the orbital-energy
        denominators D_ijab, with DIIS. The starting guess uses the energy derivative from the CID densities, which
        only sets the starting point.
        """
        o_, v_, t_ = m.o_, m.v_, m.t_
        t2, D_ijab, E_CID = correlated.t2, correlated.D_ijab, correlated.energy
        ERI, F = m.ERI, m.F
        ERI_ijab = 2.0 * ERI[o_, o_, v_, v_] - ERI.swapaxes(2, 3)[o_, o_, v_, v_]
        dERI_ijab = 2.0 * dERI[o_, o_, v_, v_] - dERI.swapaxes(2, 3)[o_, o_, v_, v_]

        dE = oe.contract('pq,pq->', df[t_, t_], correlated.D_pq) + oe.contract('pqrs,pqrs->', dERI[t_, t_, t_, t_],
                                                                              correlated.D_pqrs)
        dH_t2 = self._doubles_hamiltonian_product(m, df, dERI, t2)
        dt2 = (-dE * t2 + dH_t2) / D_ijab
        dE_proj = oe.contract('ijab,ijab->', t2, dERI_ijab) + oe.contract('ijab,ijab->', dt2, ERI_ijab)

        # The part of the residual that does not depend on dt2 is fixed by the perturbation; built once.
        driver = dERI_abij + dH_t2
        iteration = 1
        while iteration <= self.parameters['max_iterations']:
            dE_proj_old = dE_proj
            dt2_old = dt2.copy()

            residual = driver - dE_proj * t2 - E_CID * dt2 + self._doubles_hamiltonian_product(m, F, ERI, dt2)
            dt2 = dt2 + residual / D_ijab

            if self.parameters['DIIS']:
                residual_vector = np.reshape(residual, (-1))
                amplitude_vector = np.reshape(dt2, (-1))
                if iteration == 1:
                    amplitude_history = np.atleast_2d(amplitude_vector).T
                    residual_history = np.atleast_2d(residual_vector).T
                amplitude_vector, residual_history, amplitude_history = solve_general_DIIS(
                    self.parameters, residual_vector, amplitude_vector, residual_history, amplitude_history, iteration)
                dt2 = np.reshape(amplitude_vector, dt2.shape)

            dE_proj = oe.contract('ijab,ijab->', t2, dERI_ijab) + oe.contract('ijab,ijab->', dt2, ERI_ijab)
            rms_dt2 = np.sqrt(oe.contract('ijab,ijab->', dt2_old - dt2, dt2_old - dt2))
            delta_dE_proj = dE_proj_old - dE_proj
            if iteration > 1:
                if abs(delta_dE_proj) < self.parameters['e_convergence'] and rms_dt2 < self.parameters['d_convergence']:
                    break
            if iteration == self.parameters['max_iterations']:
                if abs(delta_dE_proj) > self.parameters['e_convergence'] or rms_dt2 > self.parameters['d_convergence']:
                    print("Not converged.")
            iteration += 1
        return dt2



    @staticmethod
    def _doubles_hamiltonian_product(m, f, g, c2):
        """Return the one- and two-electron couplings of doubles amplitudes c2 within the doubles space.

        Parameters
        ----------
        m : MOBasis
            MO basis bookkeeping.
        f : ndarray
            Fock matrix (or its derivative), MO basis.
        g : ndarray
            Two-electron integrals <pq|rs> (or their derivative), MO basis.
        c2 : ndarray
            Doubles amplitudes acted on.

        Returns
        -------
        ndarray
            The f and g terms of the CID doubles residual acting on c2 (the energy term excluded).
        """
        o_, v_ = m.o_, m.v_
        g_ovvo = g[o_, v_, v_, o_]
        g_ovvo_tilde = 2.0 * g_ovvo - g.swapaxes(2, 3)[o_, v_, v_, o_]
        product = oe.contract('ac,ijcb->ijab', f[v_, v_], c2)
        product += oe.contract('bc,ijac->ijab', f[v_, v_], c2)
        product -= oe.contract('ki,kjab->ijab', f[o_, o_], c2)
        product -= oe.contract('kj,ikab->ijab', f[o_, o_], c2)
        product += oe.contract('klij,klab->ijab', g[o_, o_, o_, o_], c2)
        product += oe.contract('abcd,ijcd->ijab', g[v_, v_, v_, v_], c2)
        product -= oe.contract('kbcj,ikca->ijab', g_ovvo, c2)
        product += oe.contract('kaci,kjcb->ijab', g_ovvo_tilde, c2)
        product -= oe.contract('kbic,kjac->ijab', g[o_, v_, o_, v_], c2)
        product -= oe.contract('kaci,kjbc->ijab', g_ovvo, c2)
        product += oe.contract('kbcj,ikac->ijab', g_ovvo_tilde, c2)
        product -= oe.contract('kajc,ikcb->ijab', g[o_, v_, o_, v_], c2)
        return product



    @staticmethod
    def _cid_densities(m, t2):
        """Return the CID one- and two-particle densities, fully normalized, over the active orbitals.

        Parameters
        ----------
        m : MOBasis
            MO basis bookkeeping.
        t2 : ndarray
            CID doubles amplitudes, intermediate normalization.

        Returns
        -------
        D_pq, D_pqrs : ndarray
            One- and two-particle densities; contracted with df and dERI they give the CID energy derivative.
        """
        o_, v_, t_ = m.o_, m.v_, m.t_
        N = 1 / np.sqrt(1 + oe.contract('ijab,ijab->', np.conjugate(t2), 2 * t2 - t2.swapaxes(2, 3)))
        t0_n = N
        t2_n = t2 * N
        t2_n_tilde = 2 * t2_n - t2_n.swapaxes(2, 3)

        D_pq = np.zeros_like(m.F)
        D_pq[o_, o_] -= 2 * oe.contract('jkab,ikab->ij', np.conjugate(t2_n_tilde), t2_n)
        D_pq[v_, v_] += 2 * oe.contract('ijac,ijbc->ab', np.conjugate(t2_n_tilde), t2_n)

        D_pqrs = np.zeros_like(m.ERI)
        D_pqrs[o_, o_, o_, o_] += oe.contract('klab,ijab->ijkl', np.conjugate(t2_n), t2_n_tilde)
        D_pqrs[v_, v_, v_, v_] += oe.contract('ijab,ijcd->abcd', np.conjugate(t2_n), t2_n_tilde)
        D_pqrs[v_, o_, o_, v_] += 2 * oe.contract('jkac,ikbc->aijb', np.conjugate(t2_n_tilde), t2_n_tilde)
        D_pqrs[v_, o_, v_, o_] -= 4 * oe.contract('jkac,ikbc->aibj', np.conjugate(t2_n), t2_n)
        D_pqrs[v_, o_, v_, o_] += 2 * oe.contract('jkac,ikcb->aibj', np.conjugate(t2_n), t2_n)
        D_pqrs[v_, o_, v_, o_] += 2 * oe.contract('jkca,ikbc->aibj', np.conjugate(t2_n), t2_n)
        D_pqrs[v_, o_, v_, o_] -= 4 * oe.contract('jkca,ikcb->aibj', np.conjugate(t2_n), t2_n)
        D_pqrs[o_, o_, v_, v_] += np.conjugate(t0_n) * t2_n_tilde
        D_pqrs[v_, v_, o_, o_] += np.conjugate(t2_n_tilde.swapaxes(0, 2).swapaxes(1, 3)) * t0_n
        return D_pq[t_, t_], D_pqrs[t_, t_, t_, t_]



    @staticmethod
    def _normalization_derivative(t2, dt2_dR):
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
    def _doubles_doubles_overlap(m, orbitals, N, t2, U_F, dt2_dF, U_R, half_S, dt2_dR):
        """Return the doubles-doubles contribution to Im <dPsi/dR|dPsi/dF>.

        Parameters
        ----------
        m : MOBasis
            MO basis bookkeeping.
        orbitals : {'non-canonical', 'canonical'}
            Orbital convention; selects the term list.
        N : float
            Normalization of the wavefunction.
        t2 : ndarray
            Doubles amplitudes.
        U_F, dt2_dF : ndarray
            Orbital and amplitude responses to one field direction.
        U_R, half_S, dt2_dR : ndarray
            Orbital response, half-derivative overlap, and amplitude response for one nuclear displacement.

        Returns
        -------
        float
        """
        o_, v_, o = m.o_, m.v_, m.o
        t2_tilde = 2 * t2 - t2.swapaxes(2, 3)
        dt2_dR_tilde = 2 * dt2_dR - dt2_dR.swapaxes(2, 3)
        dt2_dF_tilde = 2 * dt2_dF - dt2_dF.swapaxes(2, 3)
        U_R_half_S = U_R + half_S.T
        overlap = N**2 * oe.contract('ijab,ijab', dt2_dR_tilde, dt2_dF)

        if orbitals == 'canonical':
            overlap -= N**2 * 2.0 * oe.contract('ijab,kjab,ki', dt2_dR_tilde, t2, U_F[o_, o_])
            overlap += N**2 * 2.0 * oe.contract('ijab,ijcb,ac', dt2_dR_tilde, t2, U_F[v_, v_])

            overlap -= N**2 * 2.0 * oe.contract('klcd,mlcd,mk', dt2_dF_tilde, t2, U_R_half_S[o_, o_])
            overlap += N**2 * 2.0 * oe.contract('klcd,kled,ce', dt2_dF_tilde, t2, U_R_half_S[v_, v_])

            overlap += N**2 * 2.0 * oe.contract('ijab,kjab,km,im', t2, t2_tilde, U_F[o_, o], U_R_half_S[o_, o])
            overlap += N**2 * 2.0 * oe.contract('ijab,ijcb,ec,ea', t2, t2_tilde, U_F[v_, v_], U_R_half_S[v_, v_])
            overlap += N**2 * 2.0 * oe.contract('ijab,ijab,em,em', t2, t2_tilde, U_F[v_, o], U_R_half_S[v_, o])
            overlap -= N**2 * 2.0 * oe.contract('ijab,imab,ej,em', t2, t2_tilde, U_F[v_, o_], U_R_half_S[v_, o_])
            overlap -= N**2 * 2.0 * oe.contract('ijab,ijae,bm,em', t2, t2_tilde, U_F[v_, o], U_R_half_S[v_, o])

        if orbitals == 'non-canonical':
            overlap -= N**2 * 2.0 * oe.contract('ijab,kjab,ki', dt2_dF_tilde, t2, U_R_half_S[o_, o_])
            overlap += N**2 * 2.0 * oe.contract('ijab,ijcb,ac', dt2_dF_tilde, t2, U_R_half_S[v_, v_])

            overlap += N**2 * 2.0 * oe.contract('ijab,kjab,km,im', t2, t2_tilde, U_F[o_, o], U_R_half_S[o_, o])
            overlap += N**2 * 2.0 * oe.contract('ijab,ijab,em,em', t2, t2_tilde, U_F[v_, o], U_R_half_S[v_, o])
            overlap -= N**2 * 2.0 * oe.contract('ijab,imab,ej,em', t2, t2_tilde, U_F[v_, o_], U_R_half_S[v_, o_])
            overlap -= N**2 * 2.0 * oe.contract('ijab,ijae,bm,em', t2, t2_tilde, U_F[v_, o], U_R_half_S[v_, o])

        return overlap



    @staticmethod
    def _doubles_normalization_overlap(m, orbitals, N, dN_dR, t2, U_F, dt2_dF):
        """Return the full-normalization terms of Im <dPsi/dR|dPsi/dF> from the doubles, N dN/dR <Psi|dPsi/dF>.

        Parameters
        ----------
        m : MOBasis
            MO basis bookkeeping.
        orbitals : {'non-canonical', 'canonical'}
            Orbital convention; selects the term list.
        N, dN_dR : float
            Normalization and its derivative for one nuclear displacement.
        t2 : ndarray
            Doubles amplitudes.
        U_F, dt2_dF : ndarray
            Orbital and amplitude responses to one field direction.

        Returns
        -------
        float
        """
        o_, v_ = m.o_, m.v_
        t2_tilde = 2 * t2 - t2.swapaxes(2, 3)
        overlap = N * dN_dR * oe.contract('ijab,ijab', t2_tilde, dt2_dF)
        if orbitals == 'canonical':
            overlap -= N * dN_dR * 2.0 * oe.contract('ijab,kjab,ki', t2_tilde, t2, U_F[o_, o_])
            overlap += N * dN_dR * 2.0 * oe.contract('ijab,ijcb,ac', t2_tilde, t2, U_F[v_, v_])
        return overlap
