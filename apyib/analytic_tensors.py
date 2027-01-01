"""Contains the analytic atomic tensors built from nuclear displacements paired with a field (AATs, VG APTs)."""

from dataclasses import dataclass
import numpy as np
import opt_einsum as oe
from apyib.analytic_base import AnalyticDerivative
from apyib.perturbations import ORBITAL_RESPONSE
from apyib.mp2_wfn import mp2_wfn
from apyib.ci_wfn import ci_wfn
from apyib.utils import ConvergenceError, get_correlated_convergence, solve_general_DIIS

GAUGES = ('common-origin', 'distributed-origin')
METHODS = ('RHF', 'MP2', 'CID', 'CISD')


@dataclass
class CorrelatedReference:
    """The unperturbed correlated wavefunction the amplitude responses are built from.

    Attributes
    ----------
    method : str
        'MP2', 'CID', or 'CISD'.
    t2 : ndarray
        Doubles amplitudes, intermediate normalization.
    D_ijab : ndarray
        Orbital-energy denominators of the doubles.
    N : float
        Normalization of the wavefunction in the requested convention (1 for 'intermediate').
    t1 : ndarray or None
        Singles amplitudes (CISD only).
    D_ia : ndarray or None
        Orbital-energy denominators of the singles (CISD only).
    energy : float or None
        Correlation energy (CID and CISD; enters their amplitude equations).
    D_pq, D_pqrs : ndarray or None
        One- and two-particle densities (CID and CISD; they give the starting guess of each amplitude response).
    """
    method: str
    t2: np.ndarray
    D_ijab: np.ndarray
    N: float
    t1: np.ndarray = None
    D_ia: np.ndarray = None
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
    (Amos, Jalkanen, and Stephens, J. Phys. Chem. 92, 5571 (1988), Eqs. 14 and 15), here evaluated from the CPHF
    responses instead of displaced wavefunctions. RHF, MP2, CID, and CISD are available.

    The overlap is a sum of blocks, one per pair of excitation levels, the first label for the bra (nuclear
    derivative) and the second for the ket (field derivative): reference-reference, doubles-doubles, and the doubles
    normalization terms for every correlated method; singles-reference, reference-singles, singles-singles,
    doubles-singles, singles-doubles, and the singles normalization terms for CISD. MP2, CID, and CISD differ
    otherwise only in how the amplitudes respond to a perturbation: MP2 directly, CID and CISD by solving their
    derivative amplitude equations. Each block keeps separate canonical and non-canonical term lists: for a field,
    the non-canonical solver sets the occupied-occupied and virtual-virtual blocks of U_F to zero, and the
    non-canonical lists omit the terms that would multiply them. Terms marked "TPD Contributor - Remove" contribute to
    the two-particle density and sum to zero in total; they are kept for a later density-based formulation.

    In the pseudo-equations above each term list, repeated indices are summed; t~_ijab = 2 t_ijab - t_ijba (likewise
    dt~); U^F is the field response; and Ubar^R_pq = U^R_pq + <phi_q^R|phi_p> combines the nuclear response with the
    half-derivative overlap, the derivative on the bra orbital (Psi4's 'LEFT').
    """
    def __init__(self, parameters, perturbation):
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
            raise NotImplementedError(f"AnalyticTensor supports {METHODS}; {method} has no analytic AAT or VG APT.")
        if normalization not in ('full', 'intermediate'):
            raise ValueError(f"Unknown normalization '{normalization}'; choose 'full' or 'intermediate'.")
        if gauge not in GAUGES:
            raise ValueError(f"Unknown gauge '{gauge}'; choose from {GAUGES}.")
        field_key = self.perturbation.field_key
        if gauge == 'distributed-origin' and field_key != 'F_mag':
            raise ValueError(f"The {self.perturbation.name} has no gauge origin, so it has no distributed-origin form.")

        mo_basis_bundle = self._setup_mo_basis()
        geom = np.array(self.H.molecule.geometry().np)
        Z = np.array([self.H.molecule.Z(atom) for atom in mo_basis_bundle.atoms])
        correlated = self._correlated_reference(mo_basis_bundle, method, normalization)
        N = 1 if correlated is None else correlated.N

        orbital_hessian_R = self._build_orbital_hessian(mo_basis_bundle, ORBITAL_RESPONSE['geom'])
        orbital_hessian_F = self._build_orbital_hessian(mo_basis_bundle, ORBITAL_RESPONSE[field_key])
        if gauge == 'common-origin':
            field_response = self._field_response(mo_basis_bundle, orbital_hessian_F, orbitals, correlated)

        # One atom at a time, so the skeleton two-electron derivatives of only one atom are held. In the distributed
        # origin the field response is rebuilt with the origin on this atom, for this atom's rows only.
        electronic = np.zeros((3 * mo_basis_bundle.natom, 3))
        for atom in mo_basis_bundle.atoms:
            if gauge == 'distributed-origin':
                field_response = self._field_response(mo_basis_bundle, orbital_hessian_F, orbitals, correlated,
                                                      origin=geom[atom])
            U_F, dT1_dF, dT2_dF = field_response
            skeleton_R = self._skeleton_derivatives(mo_basis_bundle, 'geom', atom=atom)
            U_R_atom = self._solve_cphf(mo_basis_bundle, orbital_hessian_R, skeleton_R.F, skeleton_R.S, orbitals)
            for alpha in range(3):
                lambda_alpha = 3 * atom + alpha
                U_R = U_R_atom[alpha]
                #   Ubar^R_pq = U^R_pq + <phi_q^R|phi_p>, with half_S[p, q] = <phi_p^R|phi_q>
                Ubar_R = U_R + skeleton_R.half_S[alpha].T
                if correlated is not None:
                    df_dR = self._fock_derivative(mo_basis_bundle, orbital_hessian_R, U_R, skeleton_R.F[alpha],
                                                  skeleton_R.S[alpha])
                    dERI_dR = self._eri_derivative(mo_basis_bundle, orbital_hessian_R, U_R, skeleton_R.ERI[alpha])
                    dt1_dR, dt2_dR = self._amplitude_response(mo_basis_bundle, correlated, df_dR, dERI_dR)
                    dN_dR = self._normalization_derivative(correlated.t1, dt1_dR, correlated.t2, dt2_dR)
                for beta in range(3):
                    element = N**2 * self._reference_overlap(mo_basis_bundle, U_F[beta], Ubar_R)
                    if correlated is not None:
                        t1, t2 = correlated.t1, correlated.t2
                        element += self._doubles_doubles_overlap(mo_basis_bundle, orbitals, N, t2, U_F[beta],
                                                                 dT2_dF[beta], Ubar_R, dt2_dR)
                        if normalization == 'full':
                            element += self._doubles_normalization_overlap(mo_basis_bundle, orbitals, N, dN_dR, t2,
                                                                           U_F[beta], dT2_dF[beta])
                        if t1 is not None:
                            singles = (mo_basis_bundle, orbitals, N, t1, t2, U_F[beta], dT1_dF[beta], dT2_dF[beta],
                                       Ubar_R, dt1_dR, dt2_dR)
                            element += self._singles_reference_overlap(*singles)
                            element += self._reference_singles_overlap(*singles)
                            element += self._singles_singles_overlap(*singles)
                            element += self._doubles_singles_overlap(*singles)
                            element += self._singles_doubles_overlap(*singles)
                            if normalization == 'full':
                                element += self._singles_normalization_overlap(mo_basis_bundle, orbitals, N, dN_dR,
                                                                               t1, t2, U_F[beta], dT1_dF[beta])
                    electronic[lambda_alpha, beta] = element
        electronic *= self.perturbation.overlap_prefactor

        if gauge == 'common-origin':
            nuclear = self.perturbation.compute_nuclear_term(geom, Z)
        else:
            nuclear = np.zeros((3 * mo_basis_bundle.natom, 3))
        return electronic, nuclear



    def _correlated_reference(self, mo_basis_bundle, method, normalization):
        """Return the unperturbed correlated wavefunction, or None for RHF.

        Parameters
        ----------
        mo_basis_bundle : types.SimpleNamespace
            MO-basis quantities from _setup_mo_basis.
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
        elif method == 'CID':
            wfn_CID = ci_wfn(self.parameters, self.wfn)
            E_CID, t2 = wfn_CID.solve_CID()
            D_pq, D_pqrs = self._ci_densities(mo_basis_bundle, None, t2)
            reference = CorrelatedReference(method, t2, wfn_CID.D_ijab, N=1, energy=E_CID, D_pq=D_pq, D_pqrs=D_pqrs)
        else:
            wfn_CISD = ci_wfn(self.parameters, self.wfn)
            E_CISD, t1, t2 = wfn_CISD.solve_CISD()
            D_pq, D_pqrs = self._ci_densities(mo_basis_bundle, t1, t2)
            reference = CorrelatedReference(method, t2, wfn_CISD.D_ijab, N=1, t1=t1, D_ia=wfn_CISD.D_ia,
                                            energy=E_CISD, D_pq=D_pq, D_pqrs=D_pqrs)
        if normalization == 'full':
            norm_squared = 1 + oe.contract('ijab,ijab', t2, 2 * t2 - t2.swapaxes(2, 3))
            if reference.t1 is not None:
                norm_squared += 2 * oe.contract('ia,ia', reference.t1, reference.t1)
            reference.N = 1 / np.sqrt(norm_squared)
        return reference



    def _field_response(self, mo_basis_bundle, orbital_hessian_F, orbitals, correlated, origin=None):
        """Return the orbital response to the field and, for a correlated wavefunction, the doubles response.

        Parameters
        ----------
        mo_basis_bundle : types.SimpleNamespace
            MO-basis quantities from _setup_mo_basis.
        orbital_hessian_F : types.SimpleNamespace
            From _build_orbital_hessian, for the field.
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
        dT1_dF : list of ndarray or None
            dt1/dF_beta for each direction; None for RHF, and a list of None for MP2 and CID.
        dT2_dF : list of ndarray or None
            dt2/dF_beta for each direction; None for RHF.
        """
        field_key = self.perturbation.field_key
        skeleton_F = self._skeleton_derivatives(mo_basis_bundle, field_key, origin=origin)
        U_F = self._solve_cphf(mo_basis_bundle, orbital_hessian_F, skeleton_F.F, orbitals=orbitals)
        if correlated is None:
            return U_F, None, None
        dT1_dF, dT2_dF = [], []
        for beta in range(3):
            df_dF = self._fock_derivative(mo_basis_bundle, orbital_hessian_F, U_F[beta], skeleton_F.F[beta])
            dERI_dF = self._eri_derivative(mo_basis_bundle, orbital_hessian_F, U_F[beta])
            dt1_dF, dt2_dF = self._amplitude_response(mo_basis_bundle, correlated, df_dF, dERI_dF)
            dT1_dF.append(dt1_dF)
            dT2_dF.append(dt2_dF)
        return U_F, dT1_dF, dT2_dF



    def _amplitude_response(self, mo_basis_bundle, correlated, df, dERI):
        """Return the derivatives of the singles and doubles amplitudes for one perturbation.

        Parameters
        ----------
        mo_basis_bundle : types.SimpleNamespace
            MO-basis quantities from _setup_mo_basis.
        correlated : CorrelatedReference
            Unperturbed correlated wavefunction.
        df : ndarray
            Derivative of the Fock matrix, MO basis.
        dERI : ndarray
            Derivative two-electron integrals, MO basis.

        Returns
        -------
        dt1 : ndarray or None
            Derivative of the singles amplitudes (CISD); None for MP2 and CID.
        dt2 : ndarray
            Derivative of the doubles amplitudes.

        Notes
        -----
        The doubles driver is d<ab|ij>, not d<ij|ab>: for an imaginary perturbation the two are complex conjugates.
        For a real one they are equal.
        """
        o_, v_ = mo_basis_bundle.o_, mo_basis_bundle.v_
        dERI_abij = dERI.swapaxes(0, 2).swapaxes(1, 3)[o_, o_, v_, v_]
        if correlated.method == 'MP2':
            # dt2 = [d<ab|ij> + df_vv t2 - df_oo t2] / D_ijab.
            t2 = correlated.t2
            dt2 = dERI_abij.copy()
            dt2 += oe.contract('ac,ijcb->ijab', df[v_, v_], t2)
            dt2 += oe.contract('bc,ijac->ijab', df[v_, v_], t2)
            dt2 -= oe.contract('ki,kjab->ijab', df[o_, o_], t2)
            dt2 -= oe.contract('kj,ikab->ijab', df[o_, o_], t2)
            return None, dt2 / correlated.D_ijab
        if correlated.method == 'CID':
            return None, self._cid_amplitude_response(mo_basis_bundle, correlated, df, dERI, dERI_abij)
        return self._cisd_amplitude_response(mo_basis_bundle, correlated, df, dERI, dERI_abij)



    def _cid_amplitude_response(self, mo_basis_bundle, correlated, df, dERI, dERI_abij):
        """Solve the derivative CID equations for dt2.

        Parameters
        ----------
        mo_basis_bundle : types.SimpleNamespace
            MO-basis quantities from _setup_mo_basis.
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
            dt2, converged to e_convergence_correlated in the projected energy derivative and t_convergence in
            dt2 (utils.get_correlated_convergence).

        Notes
        -----
        Differentiating the CID residual gives a linear equation for dt2: d<ab|ij> - dE t2 + (dH t2) - E dt2 + (H dt2)
        = 0, with dE the projected energy derivative. Each cycle adds the residual divided by the orbital-energy
        denominators D_ijab, with DIIS. The starting guess uses the energy derivative from the CID densities, which
        only sets the starting point.
        """
        o_, v_, t_ = mo_basis_bundle.o_, mo_basis_bundle.v_, mo_basis_bundle.t_
        t2, D_ijab, E_CID = correlated.t2, correlated.D_ijab, correlated.energy
        ERI, F = mo_basis_bundle.ERI, mo_basis_bundle.F
        ERI_ijab = 2.0 * ERI[o_, o_, v_, v_] - ERI.swapaxes(2, 3)[o_, o_, v_, v_]
        dERI_ijab = 2.0 * dERI[o_, o_, v_, v_] - dERI.swapaxes(2, 3)[o_, o_, v_, v_]

        dE = oe.contract('pq,pq->', df[t_, t_], correlated.D_pq) + oe.contract('pqrs,pqrs->', dERI[t_, t_, t_, t_],
                                                                              correlated.D_pqrs)
        dH_t2 = self._doubles_hamiltonian_product(mo_basis_bundle, df, dERI, t2)
        dt2 = (-dE * t2 + dH_t2) / D_ijab
        dE_proj = oe.contract('ijab,ijab->', t2, dERI_ijab) + oe.contract('ijab,ijab->', dt2, ERI_ijab)

        # The part of the residual that does not depend on dt2 is fixed by the perturbation; built once.
        driver = dERI_abij + dH_t2
        iteration = 1
        e_convergence, t_convergence = get_correlated_convergence(self.parameters)
        while iteration <= self.parameters['max_iterations']:
            dE_proj_old = dE_proj
            dt2_old = dt2.copy()

            residual = (driver - dE_proj * t2 - E_CID * dt2
                        + self._doubles_hamiltonian_product(mo_basis_bundle, F, ERI, dt2))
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
            norm_delta_dt2 = np.linalg.norm(dt2_old - dt2)
            delta_dE_proj = dE_proj_old - dE_proj
            converged = abs(delta_dE_proj) < e_convergence and norm_delta_dt2 < t_convergence
            if iteration > 1 and converged:
                break
            if iteration == self.parameters['max_iterations'] and not converged:
                raise ConvergenceError('CID amplitude response', iteration,
                                       {'dE': abs(delta_dE_proj), 'dt2': norm_delta_dt2},
                                       {'dE': e_convergence, 'dt2': t_convergence})
            iteration += 1
        return dt2



    def _cisd_amplitude_response(self, mo_basis_bundle, correlated, df, dERI, dERI_abij):
        """Solve the derivative CISD equations for dt1 and dt2.

        Parameters
        ----------
        mo_basis_bundle : types.SimpleNamespace
            MO-basis quantities from _setup_mo_basis.
        correlated : CorrelatedReference
            Unperturbed CISD wavefunction.
        df : ndarray
            Derivative of the Fock matrix, MO basis.
        dERI : ndarray
            Derivative two-electron integrals, MO basis.
        dERI_abij : ndarray
            The d<ab|ij> block of dERI, the driver of the doubles equations.

        Returns
        -------
        dt1, dt2 : ndarray
            Converged to e_convergence_correlated in the projected energy derivative and t_convergence in dt1
            and dt2 (utils.get_correlated_convergence).

        Notes
        -----
        As for CID, with the singles added: the singles driver is df_ai (not df_ia, for the same reason as the doubles
        driver), and the singles and doubles couple through the f_ov and three-occupied/three-virtual integrals. Each
        cycle adds each residual divided by its orbital-energy denominators, D_ia or D_ijab, with DIIS on the two
        together. The starting guess uses the energy derivative from the CISD densities, which only sets the starting
        point.
        """
        o_, v_, t_ = mo_basis_bundle.o_, mo_basis_bundle.v_, mo_basis_bundle.t_
        t1, t2, E_CISD = correlated.t1, correlated.t2, correlated.energy
        D_ia, D_ijab = correlated.D_ia, correlated.D_ijab
        ERI, F = mo_basis_bundle.ERI, mo_basis_bundle.F
        ERI_ijab = 2.0 * ERI[o_, o_, v_, v_] - ERI.swapaxes(2, 3)[o_, o_, v_, v_]
        dERI_ijab = 2.0 * dERI[o_, o_, v_, v_] - dERI.swapaxes(2, 3)[o_, o_, v_, v_]

        def projected_energy_derivative(dt1, dt2):
            return (2.0 * oe.contract('ia,ia->', t1, df[o_, v_]) + oe.contract('ijab,ijab->', t2, dERI_ijab)
                    + 2.0 * oe.contract('ia,ia->', dt1, F[o_, v_]) + oe.contract('ijab,ijab->', dt2, ERI_ijab))

        dE = oe.contract('pq,pq->', df[t_, t_], correlated.D_pq) + oe.contract('pqrs,pqrs->', dERI[t_, t_, t_, t_],
                                                                              correlated.D_pqrs)
        # The parts of the residuals that do not depend on dt1 and dt2 are fixed by the perturbation; built once.
        dH_singles = self._singles_hamiltonian_product(mo_basis_bundle, df, dERI, t1, t2)
        dH_doubles = (self._singles_doubles_coupling(mo_basis_bundle, dERI, t1)
                      + self._doubles_hamiltonian_product(mo_basis_bundle, df, dERI, t2))
        dt1 = (-dE * t1 + dH_singles) / D_ia
        dt2 = (-dE * t2 + dH_doubles) / D_ijab
        dE_proj = projected_energy_derivative(dt1, dt2)
        driver_singles = df.swapaxes(0, 1)[o_, v_] + dH_singles
        driver_doubles = dERI_abij + dH_doubles

        iteration = 1
        e_convergence, t_convergence = get_correlated_convergence(self.parameters)
        while iteration <= self.parameters['max_iterations']:
            dE_proj_old = dE_proj
            dt1_old = dt1.copy()
            dt2_old = dt2.copy()

            residual_singles = (driver_singles - dE_proj * t1 - E_CISD * dt1
                                + self._singles_hamiltonian_product(mo_basis_bundle, F, ERI, dt1, dt2))
            residual_doubles = (driver_doubles - dE_proj * t2 - E_CISD * dt2
                                + self._singles_doubles_coupling(mo_basis_bundle, ERI, dt1)
                                + self._doubles_hamiltonian_product(mo_basis_bundle, F, ERI, dt2))
            dt1 = dt1 + residual_singles / D_ia
            dt2 = dt2 + residual_doubles / D_ijab

            if self.parameters['DIIS']:
                residual_vector = np.concatenate((np.reshape(residual_singles, (-1)),
                                                  np.reshape(residual_doubles, (-1))))
                amplitude_vector = np.concatenate((np.reshape(dt1, (-1)), np.reshape(dt2, (-1))))
                if iteration == 1:
                    amplitude_history = np.atleast_2d(amplitude_vector).T
                    residual_history = np.atleast_2d(residual_vector).T
                amplitude_vector, residual_history, amplitude_history = solve_general_DIIS(
                    self.parameters, residual_vector, amplitude_vector, residual_history, amplitude_history, iteration)
                dt1 = np.reshape(amplitude_vector[:dt1.size], dt1.shape)
                dt2 = np.reshape(amplitude_vector[dt1.size:], dt2.shape)

            dE_proj = projected_energy_derivative(dt1, dt2)
            norm_delta_dt1 = np.linalg.norm(dt1_old - dt1)
            norm_delta_dt2 = np.linalg.norm(dt2_old - dt2)
            delta_dE_proj = dE_proj_old - dE_proj
            converged = (abs(delta_dE_proj) < e_convergence
                         and norm_delta_dt1 < t_convergence and norm_delta_dt2 < t_convergence)
            if iteration > 1 and converged:
                break
            if iteration == self.parameters['max_iterations'] and not converged:
                raise ConvergenceError('CISD amplitude response', iteration,
                                       {'dE': abs(delta_dE_proj), 'dt1': norm_delta_dt1, 'dt2': norm_delta_dt2},
                                       {'dE': e_convergence, 'dt1': t_convergence, 'dt2': t_convergence})
            iteration += 1
        return dt1, dt2



    @staticmethod
    def _singles_hamiltonian_product(mo_basis_bundle, f, g, c1, c2):
        """Return the one- and two-electron couplings of c1 and c2 into the singles space.

        Parameters
        ----------
        mo_basis_bundle : types.SimpleNamespace
            MO-basis quantities from _setup_mo_basis.
        f : ndarray
            Fock matrix (or its derivative), MO basis.
        g : ndarray
            Two-electron integrals <pq|rs> (or their derivative), MO basis.
        c1, c2 : ndarray
            Singles and doubles amplitudes acted on.

        Returns
        -------
        ndarray
            The f and g terms of the CISD singles residual acting on c1 and c2 (the energy term excluded).
        """
        o_, v_ = mo_basis_bundle.o_, mo_basis_bundle.v_
        product = -oe.contract('ji,ja->ia', f[o_, o_], c1)
        product += oe.contract('ab,ib->ia', f[v_, v_], c1)
        product += oe.contract('jabi,jb->ia', 2.0 * g[o_, v_, v_, o_] - g.swapaxes(2, 3)[o_, v_, v_, o_], c1)
        product += oe.contract('jb,ijab->ia', f[o_, v_], 2.0 * c2 - c2.swapaxes(2, 3))
        product += oe.contract('ajbc,ijbc->ia', 2.0 * g[v_, o_, v_, v_] - g.swapaxes(2, 3)[v_, o_, v_, v_], c2)
        product -= oe.contract('kjib,kjab->ia', 2.0 * g[o_, o_, o_, v_] - g.swapaxes(2, 3)[o_, o_, o_, v_], c2)
        return product



    @staticmethod
    def _singles_doubles_coupling(mo_basis_bundle, g, c1):
        """Return the two-electron coupling of singles amplitudes c1 into the doubles space.

        Parameters
        ----------
        mo_basis_bundle : types.SimpleNamespace
            MO-basis quantities from _setup_mo_basis.
        g : ndarray
            Two-electron integrals <pq|rs> (or their derivative), MO basis.
        c1 : ndarray
            Singles amplitudes acted on.

        Returns
        -------
        ndarray
        """
        o_, v_ = mo_basis_bundle.o_, mo_basis_bundle.v_
        coupling = oe.contract('abcj,ic->ijab', g[v_, v_, v_, o_], c1)
        coupling += oe.contract('abic,jc->ijab', g[v_, v_, o_, v_], c1)
        coupling -= oe.contract('kbij,ka->ijab', g[o_, v_, o_, o_], c1)
        coupling -= oe.contract('akij,kb->ijab', g[v_, o_, o_, o_], c1)
        return coupling



    @staticmethod
    def _doubles_hamiltonian_product(mo_basis_bundle, f, g, c2):
        """Return the one- and two-electron couplings of doubles amplitudes c2 within the doubles space.

        Parameters
        ----------
        mo_basis_bundle : types.SimpleNamespace
            MO-basis quantities from _setup_mo_basis.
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
        o_, v_ = mo_basis_bundle.o_, mo_basis_bundle.v_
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
    def _ci_densities(mo_basis_bundle, t1, t2):
        """Return the CI one- and two-particle densities, fully normalized, over the active orbitals.

        Parameters
        ----------
        mo_basis_bundle : types.SimpleNamespace
            MO-basis quantities from _setup_mo_basis.
        t1 : ndarray or None
            CISD singles amplitudes, intermediate normalization; None for CID.
        t2 : ndarray
            Doubles amplitudes, intermediate normalization.

        Returns
        -------
        D_pq, D_pqrs : ndarray
            One- and two-particle densities; contracted with df and dERI they give the CI energy derivative, used
            only as the starting guess of the amplitude responses.
        """
        o_, v_, t_ = mo_basis_bundle.o_, mo_basis_bundle.v_, mo_basis_bundle.t_
        norm_squared = 1 + oe.contract('ijab,ijab->', np.conjugate(t2), 2 * t2 - t2.swapaxes(2, 3))
        if t1 is not None:
            norm_squared += 2 * oe.contract('ia,ia->', np.conjugate(t1), t1)
        N = 1 / np.sqrt(norm_squared)
        t0_n = N
        t2_n = t2 * N
        t2_n_tilde = 2 * t2_n - t2_n.swapaxes(2, 3)

        D_pq = np.zeros_like(mo_basis_bundle.F)
        D_pq[o_, o_] -= 2 * oe.contract('jkab,ikab->ij', np.conjugate(t2_n_tilde), t2_n)
        D_pq[v_, v_] += 2 * oe.contract('ijac,ijbc->ab', np.conjugate(t2_n_tilde), t2_n)

        D_pqrs = np.zeros_like(mo_basis_bundle.ERI)
        D_pqrs[o_, o_, o_, o_] += oe.contract('klab,ijab->ijkl', np.conjugate(t2_n), t2_n_tilde)
        D_pqrs[v_, v_, v_, v_] += oe.contract('ijab,ijcd->abcd', np.conjugate(t2_n), t2_n_tilde)
        D_pqrs[v_, o_, o_, v_] += 2 * oe.contract('jkac,ikbc->aijb', np.conjugate(t2_n_tilde), t2_n_tilde)
        D_pqrs[v_, o_, v_, o_] -= 4 * oe.contract('jkac,ikbc->aibj', np.conjugate(t2_n), t2_n)
        D_pqrs[v_, o_, v_, o_] += 2 * oe.contract('jkac,ikcb->aibj', np.conjugate(t2_n), t2_n)
        D_pqrs[v_, o_, v_, o_] += 2 * oe.contract('jkca,ikbc->aibj', np.conjugate(t2_n), t2_n)
        D_pqrs[v_, o_, v_, o_] -= 4 * oe.contract('jkca,ikcb->aibj', np.conjugate(t2_n), t2_n)
        D_pqrs[o_, o_, v_, v_] += np.conjugate(t0_n) * t2_n_tilde
        D_pqrs[v_, v_, o_, o_] += np.conjugate(t2_n_tilde.swapaxes(0, 2).swapaxes(1, 3)) * t0_n

        if t1 is not None:
            t1_n = t1 * N
            D_pq[o_, o_] -= 2 * oe.contract('ja,ia->ij', np.conjugate(t1_n), t1_n)
            D_pq[v_, v_] += 2 * oe.contract('ia,ib->ab', np.conjugate(t1_n), t1_n)
            D_pq[o_, v_] += 2 * np.conjugate(t0_n) * t1_n + 2 * oe.contract('jb,ijab->ia', np.conjugate(t1_n),
                                                                             t2_n - t2_n.swapaxes(2, 3))
            D_pq[v_, o_] += 2 * np.conjugate(t1_n.T) * t0_n + 2 * oe.contract('ijab,jb->ai',
                                                                               np.conjugate(t2_n - t2_n.swapaxes(2, 3)),
                                                                               t1_n)
            D_pqrs[o_, v_, v_, o_] += 4 * oe.contract('ja,ib->iabj', np.conjugate(t1_n), t1_n)
            D_pqrs[o_, v_, o_, v_] -= 2 * oe.contract('ja,ib->iajb', np.conjugate(t1_n), t1_n)
            D_pqrs[v_, o_, v_, v_] += 2 * oe.contract('ja,ijcb->aibc', np.conjugate(t1_n), t2_n_tilde)
            D_pqrs[o_, v_, o_, o_] -= 2 * oe.contract('kjab,ib->iajk', np.conjugate(t2_n_tilde), t1_n)
            D_pqrs[v_, v_, v_, o_] += 2 * oe.contract('jiab,jc->abci', np.conjugate(t2_n_tilde), t1_n)
            D_pqrs[o_, o_, o_, v_] -= 2 * oe.contract('kb,ijba->ijka', np.conjugate(t1_n), t2_n_tilde)
        return D_pq[t_, t_], D_pqrs[t_, t_, t_, t_]



    @staticmethod
    def _normalization_derivative(t1, dt1_dR, t2, dt2_dR):
        """Return dN/dR for the full normalization N = 1 / sqrt(1 + 2 <t1|t1> + <t2|2 t2 - t2~>).

        Parameters
        ----------
        t1, dt1_dR : ndarray or None
            Singles amplitudes and their derivative (CISD); None for MP2 and CID.
        t2, dt2_dR : ndarray
            Doubles amplitudes and their derivative.

        Returns
        -------
        float
        """
        t2_tilde = 2 * t2 - t2.swapaxes(2, 3)
        norm_squared = 1 + oe.contract('ijab,ijab', np.conjugate(t2), t2_tilde)
        d_norm_squared = (oe.contract('ijab,ijab', np.conjugate(dt2_dR), t2_tilde)
                          + oe.contract('ijab,ijab', dt2_dR, np.conjugate(t2_tilde)))
        if t1 is not None:
            norm_squared += 2 * oe.contract('ia,ia', np.conjugate(t1), t1)
            d_norm_squared += (2 * oe.contract('ia,ia', np.conjugate(dt1_dR), t1)
                               + 2 * oe.contract('ia,ia', dt1_dR, np.conjugate(t1)))
        return -(1 / np.sqrt(norm_squared**3)) * 0.5 * d_norm_squared



    @staticmethod
    def _reference_overlap(mo_basis_bundle, U_F, Ubar_R):
        """Return Im <dPhi/dR|dPhi/dF> for the reference determinant.

        Parameters
        ----------
        mo_basis_bundle : types.SimpleNamespace
            MO-basis quantities from _setup_mo_basis.
        U_F : ndarray
            Orbital response to one field direction.
        Ubar_R : ndarray
            Ubar^R_pq = U^R_pq + <phi_q^R|phi_p> for one nuclear displacement.

        Returns
        -------
        float
        """
        o, v_ = mo_basis_bundle.o, mo_basis_bundle.v_
        #   2 U^F_em Ubar^R_em, the 2 from the two spins
        return 2 * oe.contract('em,em', U_F[v_, o], Ubar_R[v_, o])



    @staticmethod
    def _doubles_doubles_overlap(mo_basis_bundle, orbitals, N, t2, U_F, dt2_dF, Ubar_R, dt2_dR):
        """Return the doubles-doubles contribution to Im <dPsi/dR|dPsi/dF>.

        Parameters
        ----------
        mo_basis_bundle : types.SimpleNamespace
            MO-basis quantities from _setup_mo_basis.
        orbitals : {'non-canonical', 'canonical'}
            Orbital convention; selects the term list.
        N : float
            Normalization of the wavefunction.
        t2 : ndarray
            Doubles amplitudes.
        U_F, dt2_dF : ndarray
            Orbital and amplitude responses to one field direction.
        Ubar_R, dt2_dR : ndarray
            Ubar^R_pq = U^R_pq + <phi_q^R|phi_p> and the amplitude response for one nuclear displacement.

        Returns
        -------
        float
        """
        o_, v_, o = mo_basis_bundle.o_, mo_basis_bundle.v_, mo_basis_bundle.o
        t2_tilde = 2 * t2 - t2.swapaxes(2, 3)
        dt2_dR_tilde = 2 * dt2_dR - dt2_dR.swapaxes(2, 3)
        dt2_dF_tilde = 2 * dt2_dF - dt2_dF.swapaxes(2, 3)

        if orbitals == 'canonical':
            #   N^2 [ dt~^R_ijab dt^F_ijab
            #         - 2 dt~^R_ijab t_kjab U^F_ki + 2 dt~^R_ijab t_ijcb U^F_ac
            #         - 2 dt~^F_klcd t_mlcd Ubar^R_mk + 2 dt~^F_klcd t_kled Ubar^R_ce
            #         + 2 t_ijab t~_kjab U^F_km Ubar^R_im + 2 t_ijab t~_ijcb U^F_ec Ubar^R_ea
            #         + 2 t_ijab t~_ijab U^F_em Ubar^R_em - 2 t_ijab t~_imab U^F_ej Ubar^R_em
            #         - 2 t_ijab t~_ijae U^F_bm Ubar^R_em ]
            return N**2 * (oe.contract('ijab,ijab', dt2_dR_tilde, dt2_dF)
                           - 2 * oe.contract('ijab,kjab,ki', dt2_dR_tilde, t2, U_F[o_, o_])
                           + 2 * oe.contract('ijab,ijcb,ac', dt2_dR_tilde, t2, U_F[v_, v_])
                           - 2 * oe.contract('klcd,mlcd,mk', dt2_dF_tilde, t2, Ubar_R[o_, o_])
                           + 2 * oe.contract('klcd,kled,ce', dt2_dF_tilde, t2, Ubar_R[v_, v_])
                           + 2 * oe.contract('ijab,kjab,km,im', t2, t2_tilde, U_F[o_, o], Ubar_R[o_, o])
                           + 2 * oe.contract('ijab,ijcb,ec,ea', t2, t2_tilde, U_F[v_, v_], Ubar_R[v_, v_])
                           + 2 * oe.contract('ijab,ijab,em,em', t2, t2_tilde, U_F[v_, o], Ubar_R[v_, o])
                           - 2 * oe.contract('ijab,imab,ej,em', t2, t2_tilde, U_F[v_, o_], Ubar_R[v_, o_])
                           - 2 * oe.contract('ijab,ijae,bm,em', t2, t2_tilde, U_F[v_, o], Ubar_R[v_, o]))

        #   N^2 [ dt~^R_ijab dt^F_ijab
        #         - 2 dt~^F_ijab t_kjab Ubar^R_ki + 2 dt~^F_ijab t_ijcb Ubar^R_ac
        #         + 2 t_ijab t~_kjab U^F_km Ubar^R_im + 2 t_ijab t~_ijab U^F_em Ubar^R_em
        #         - 2 t_ijab t~_imab U^F_ej Ubar^R_em - 2 t_ijab t~_ijae U^F_bm Ubar^R_em ]
        return N**2 * (oe.contract('ijab,ijab', dt2_dR_tilde, dt2_dF)
                       - 2 * oe.contract('ijab,kjab,ki', dt2_dF_tilde, t2, Ubar_R[o_, o_])
                       + 2 * oe.contract('ijab,ijcb,ac', dt2_dF_tilde, t2, Ubar_R[v_, v_])
                       + 2 * oe.contract('ijab,kjab,km,im', t2, t2_tilde, U_F[o_, o], Ubar_R[o_, o])
                       + 2 * oe.contract('ijab,ijab,em,em', t2, t2_tilde, U_F[v_, o], Ubar_R[v_, o])
                       - 2 * oe.contract('ijab,imab,ej,em', t2, t2_tilde, U_F[v_, o_], Ubar_R[v_, o_])
                       - 2 * oe.contract('ijab,ijae,bm,em', t2, t2_tilde, U_F[v_, o], Ubar_R[v_, o]))



    @staticmethod
    def _doubles_normalization_overlap(mo_basis_bundle, orbitals, N, dN_dR, t2, U_F, dt2_dF):
        """Return the full-normalization terms of Im <dPsi/dR|dPsi/dF> from the doubles, N dN/dR <Psi|dPsi/dF>.

        Parameters
        ----------
        mo_basis_bundle : types.SimpleNamespace
            MO-basis quantities from _setup_mo_basis.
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
        o_, v_ = mo_basis_bundle.o_, mo_basis_bundle.v_
        t2_tilde = 2 * t2 - t2.swapaxes(2, 3)

        if orbitals == 'canonical':
            #   N dN/dR [ t~_ijab dt^F_ijab - 2 t~_ijab t_kjab U^F_ki + 2 t~_ijab t_ijcb U^F_ac ]
            return N * dN_dR * (oe.contract('ijab,ijab', t2_tilde, dt2_dF)
                                - 2 * oe.contract('ijab,kjab,ki', t2_tilde, t2, U_F[o_, o_])
                                + 2 * oe.contract('ijab,ijcb,ac', t2_tilde, t2, U_F[v_, v_]))

        #   N dN/dR t~_ijab dt^F_ijab
        return N * dN_dR * oe.contract('ijab,ijab', t2_tilde, dt2_dF)



    @staticmethod
    def _singles_reference_overlap(mo_basis_bundle, orbitals, N, t1, t2, U_F, dt1_dF, dt2_dF, Ubar_R, dt1_dR, dt2_dR):
        """Return the singles-reference contribution to Im <dPsi/dR|dPsi/dF> (CISD): singles in the nuclear
        derivative, reference in the field derivative.

        Parameters
        ----------
        mo_basis_bundle : types.SimpleNamespace
            MO-basis quantities from _setup_mo_basis.
        orbitals : {'non-canonical', 'canonical'}
            Orbital convention; selects the term list.
        N : float
            Normalization of the wavefunction.
        t1, t2 : ndarray
            Singles and doubles amplitudes.
        U_F, dt1_dF, dt2_dF : ndarray
            Orbital and amplitude responses to one field direction.
        Ubar_R, dt1_dR, dt2_dR : ndarray
            Ubar^R_pq = U^R_pq + <phi_q^R|phi_p> and the amplitude responses for one nuclear displacement.

        Returns
        -------
        float
        """
        o_, v_, o = mo_basis_bundle.o_, mo_basis_bundle.v_, mo_basis_bundle.o

        if orbitals == 'canonical':
            #   2 N^2 [ dt^R_ia U^F_ai + t_ia U^F_ei Ubar^R_ea - t_ia U^F_am Ubar^R_im ]
            return 2 * N**2 * (oe.contract('ia,ai', dt1_dR, U_F[v_, o_])
                               + oe.contract('ia,ei,ea', t1, U_F[v_, o_], Ubar_R[v_, v_])
                               - oe.contract('ia,am,im', t1, U_F[v_, o], Ubar_R[o_, o]))

        #   2 N^2 [ dt^R_ia U^F_ai + t_ia U^F_ei Ubar^R_ea - t_ia U^F_am Ubar^R_im ]
        return 2 * N**2 * (oe.contract('ia,ai', dt1_dR, U_F[v_, o_])
                           + oe.contract('ia,ei,ea', t1, U_F[v_, o_], Ubar_R[v_, v_])
                           - oe.contract('ia,am,im', t1, U_F[v_, o], Ubar_R[o_, o]))



    @staticmethod
    def _reference_singles_overlap(mo_basis_bundle, orbitals, N, t1, t2, U_F, dt1_dF, dt2_dF, Ubar_R, dt1_dR, dt2_dR):
        """Return the reference-singles contribution to Im <dPsi/dR|dPsi/dF> (CISD): reference in the nuclear
        derivative, singles in the field derivative.

        Parameters
        ----------
        mo_basis_bundle : types.SimpleNamespace
            MO-basis quantities from _setup_mo_basis.
        orbitals : {'non-canonical', 'canonical'}
            Orbital convention; selects the term list.
        N : float
            Normalization of the wavefunction.
        t1, t2 : ndarray
            Singles and doubles amplitudes.
        U_F, dt1_dF, dt2_dF : ndarray
            Orbital and amplitude responses to one field direction.
        Ubar_R, dt1_dR, dt2_dR : ndarray
            Ubar^R_pq = U^R_pq + <phi_q^R|phi_p> and the amplitude responses for one nuclear displacement.

        Returns
        -------
        float
        """
        o_, v_, o = mo_basis_bundle.o_, mo_basis_bundle.v_, mo_basis_bundle.o

        if orbitals == 'canonical':
            #   2 N^2 [ dt^F_kc Ubar^R_ck + t_kc U^F_fc Ubar^R_fk - t_kc U^F_kn Ubar^R_cn ]
            return 2 * N**2 * (oe.contract('kc,ck', dt1_dF, Ubar_R[v_, o_])
                               + oe.contract('kc,fc,fk', t1, U_F[v_, v_], Ubar_R[v_, o_])
                               - oe.contract('kc,kn,cn', t1, U_F[o_, o], Ubar_R[v_, o]))

        #   2 N^2 [ dt^F_ia Ubar^R_ai - t_ia U^F_im Ubar^R_am ]
        return 2 * N**2 * (oe.contract('ia,ai', dt1_dF, Ubar_R[v_, o_])
                           - oe.contract('ia,im,am', t1, U_F[o_, o], Ubar_R[v_, o]))



    @staticmethod
    def _singles_singles_overlap(mo_basis_bundle, orbitals, N, t1, t2, U_F, dt1_dF, dt2_dF, Ubar_R, dt1_dR, dt2_dR):
        """Return the singles-singles contribution to Im <dPsi/dR|dPsi/dF> (CISD).

        Parameters
        ----------
        mo_basis_bundle : types.SimpleNamespace
            MO-basis quantities from _setup_mo_basis.
        orbitals : {'non-canonical', 'canonical'}
            Orbital convention; selects the term list.
        N : float
            Normalization of the wavefunction.
        t1, t2 : ndarray
            Singles and doubles amplitudes.
        U_F, dt1_dF, dt2_dF : ndarray
            Orbital and amplitude responses to one field direction.
        Ubar_R, dt1_dR, dt2_dR : ndarray
            Ubar^R_pq = U^R_pq + <phi_q^R|phi_p> and the amplitude responses for one nuclear displacement.

        Returns
        -------
        float
        """
        o_, v_, o = mo_basis_bundle.o_, mo_basis_bundle.v_, mo_basis_bundle.o

        if orbitals == 'canonical':
            #   2 N^2 [ dt^R_ia dt^F_ia
            #           + dt^R_kc U^F_cf t_kf - dt^R_kc U^F_nk t_nc
            #           + dt^F_ia Ubar^R_ae t_ie - dt^F_ia Ubar^R_mi t_ma
            #           + t_kc U^F_fc Ubar^R_fa t_ka - t_kc U^F_fc Ubar^R_ik t_if - t_kc U^F_kn Ubar^R_ca t_na
            #           + t_kc U^F_kn Ubar^R_in t_ic + 2 t_kc U^F_kc Ubar^R_ia t_ia + 2 t_kc U^F_fn Ubar^R_fn t_kc
            #           - t_kc U^F_fn Ubar^R_fk t_nc - t_kc U^F_fn Ubar^R_cn t_kf + 2 t_kc U^F_fn Ubar^R_ck t_nf ]
            return 2 * N**2 * (oe.contract('ia,ia', dt1_dR, dt1_dF)
                               + oe.contract('kc,cf,kf', dt1_dR, U_F[v_, v_], t1)
                               - oe.contract('kc,nk,nc', dt1_dR, U_F[o_, o_], t1)
                               + oe.contract('ia,ae,ie', dt1_dF, Ubar_R[v_, v_], t1)
                               - oe.contract('ia,mi,ma', dt1_dF, Ubar_R[o_, o_], t1)
                               + oe.contract('kc,fc,fa,ka', t1, U_F[v_, v_], Ubar_R[v_, v_], t1)
                               # TPD Contributor - Remove
                               - oe.contract('kc,fc,ik,if', t1, U_F[v_, v_], Ubar_R[o_, o_], t1)
                               # TPD Contributor - Remove
                               - oe.contract('kc,kn,ca,na', t1, U_F[o_, o_], Ubar_R[v_, v_], t1)
                               + oe.contract('kc,kn,in,ic', t1, U_F[o_, o], Ubar_R[o_, o], t1)
                               # TPD Contributor - Remove
                               + 2 * oe.contract('kc,kc,ia,ia', t1, U_F[o_, v_], Ubar_R[o_, v_], t1)
                               + 2 * oe.contract('kc,fn,fn,kc', t1, U_F[v_, o], Ubar_R[v_, o], t1)
                               - oe.contract('kc,fn,fk,nc', t1, U_F[v_, o_], Ubar_R[v_, o_], t1)
                               - oe.contract('kc,fn,cn,kf', t1, U_F[v_, o], Ubar_R[v_, o], t1)
                               # TPD Contributor - Remove
                               + 2 * oe.contract('kc,fn,ck,nf', t1, U_F[v_, o_], Ubar_R[v_, o_], t1))

        #   2 N^2 [ dt^R_ia dt^F_ia + dt^F_ia Ubar^R_ae t_ie - dt^F_ia Ubar^R_mi t_ma
        #           + t_ia U^F_im Ubar^R_km t_ka + 2 t_ia U^F_ia Ubar^R_kc t_kc + 2 t_ia U^F_em Ubar^R_em t_ia
        #           - t_ia U^F_em Ubar^R_ei t_ma - t_ia U^F_em Ubar^R_am t_ie + 2 t_ia U^F_em Ubar^R_ai t_me ]
        return 2 * N**2 * (oe.contract('ia,ia', dt1_dR, dt1_dF)
                           + oe.contract('ia,ae,ie', dt1_dF, Ubar_R[v_, v_], t1)
                           - oe.contract('ia,mi,ma', dt1_dF, Ubar_R[o_, o_], t1)
                           + oe.contract('ia,im,km,ka', t1, U_F[o_, o], Ubar_R[o_, o], t1)
                           + 2 * oe.contract('ia,ia,kc,kc', t1, U_F[o_, v_], Ubar_R[o_, v_], t1)
                           + 2 * oe.contract('ia,em,em,ia', t1, U_F[v_, o], Ubar_R[v_, o], t1)
                           - oe.contract('ia,em,ei,ma', t1, U_F[v_, o_], Ubar_R[v_, o_], t1)
                           - oe.contract('ia,em,am,ie', t1, U_F[v_, o], Ubar_R[v_, o], t1)
                           + 2 * oe.contract('ia,em,ai,me', t1, U_F[v_, o_], Ubar_R[v_, o_], t1))



    @staticmethod
    def _doubles_singles_overlap(mo_basis_bundle, orbitals, N, t1, t2, U_F, dt1_dF, dt2_dF, Ubar_R, dt1_dR, dt2_dR):
        """Return the doubles-singles contribution to Im <dPsi/dR|dPsi/dF> (CISD): doubles in the nuclear
        derivative, singles in the field derivative.

        Parameters
        ----------
        mo_basis_bundle : types.SimpleNamespace
            MO-basis quantities from _setup_mo_basis.
        orbitals : {'non-canonical', 'canonical'}
            Orbital convention; selects the term list.
        N : float
            Normalization of the wavefunction.
        t1, t2 : ndarray
            Singles and doubles amplitudes.
        U_F, dt1_dF, dt2_dF : ndarray
            Orbital and amplitude responses to one field direction.
        Ubar_R, dt1_dR, dt2_dR : ndarray
            Ubar^R_pq = U^R_pq + <phi_q^R|phi_p> and the amplitude responses for one nuclear displacement.

        Returns
        -------
        float
        """
        o_, v_, o = mo_basis_bundle.o_, mo_basis_bundle.v_, mo_basis_bundle.o
        t2_tilde = 2 * t2 - t2.swapaxes(2, 3)
        dt2_dR_tilde = 2 * dt2_dR - dt2_dR.swapaxes(2, 3)

        if orbitals == 'canonical':
            #   2 N^2 [ dt~^R_ijab U^F_bj t_ia + dt^F_kc Ubar^R_ia t~_ikac
            #           + t_kc U^F_fc Ubar^R_ia t~_ikaf - t_kc U^F_kn Ubar^R_ia t~_inac
            #           - t_kc U^F_fn Ubar^R_ik t~_incf - t_kc U^F_fn Ubar^R_in t~_ikfc
            #           + t_kc U^F_fn Ubar^R_ca t~_knaf + t_kc U^F_fn Ubar^R_fa t~_knca ]
            return 2 * N**2 * (oe.contract('ijab,bj,ia', dt2_dR_tilde, U_F[v_, o_], t1)
                               + oe.contract('kc,ia,ikac', dt1_dF, Ubar_R[o_, v_], t2_tilde)
                               # TPD Contributor - Remove
                               + oe.contract('kc,fc,ia,ikaf', t1, U_F[v_, v_], Ubar_R[o_, v_], t2_tilde)
                               # TPD Contributor - Remove
                               - oe.contract('kc,kn,ia,inac', t1, U_F[o_, o_], Ubar_R[o_, v_], t2_tilde)
                               # TPD Contributor - Remove
                               - oe.contract('kc,fn,ik,incf', t1, U_F[v_, o_], Ubar_R[o_, o_], t2_tilde)
                               - oe.contract('kc,fn,in,ikfc', t1, U_F[v_, o], Ubar_R[o_, o], t2_tilde)
                               # TPD Contributor - Remove
                               + oe.contract('kc,fn,ca,knaf', t1, U_F[v_, o_], Ubar_R[v_, v_], t2_tilde)
                               + oe.contract('kc,fn,fa,knca', t1, U_F[v_, o_], Ubar_R[v_, v_], t2_tilde))

        #   2 N^2 [ dt~^R_ijab U^F_bj t_ia + dt^F_ia Ubar^R_kc t~_ikac
        #           - t_ia U^F_em Ubar^R_km t~_kiea + t_ia U^F_em Ubar^R_ec t~_imac ]
        return 2 * N**2 * (oe.contract('ijab,bj,ia', dt2_dR_tilde, U_F[v_, o_], t1)
                           + oe.contract('ia,kc,ikac', dt1_dF, Ubar_R[o_, v_], t2_tilde)
                           - oe.contract('ia,em,km,kiea', t1, U_F[v_, o], Ubar_R[o_, o], t2_tilde)
                           + oe.contract('ia,em,ec,imac', t1, U_F[v_, o_], Ubar_R[v_, v_], t2_tilde))



    @staticmethod
    def _singles_doubles_overlap(mo_basis_bundle, orbitals, N, t1, t2, U_F, dt1_dF, dt2_dF, Ubar_R, dt1_dR, dt2_dR):
        """Return the singles-doubles contribution to Im <dPsi/dR|dPsi/dF> (CISD): singles in the nuclear
        derivative, doubles in the field derivative.

        Parameters
        ----------
        mo_basis_bundle : types.SimpleNamespace
            MO-basis quantities from _setup_mo_basis.
        orbitals : {'non-canonical', 'canonical'}
            Orbital convention; selects the term list.
        N : float
            Normalization of the wavefunction.
        t1, t2 : ndarray
            Singles and doubles amplitudes.
        U_F, dt1_dF, dt2_dF : ndarray
            Orbital and amplitude responses to one field direction.
        Ubar_R, dt1_dR, dt2_dR : ndarray
            Ubar^R_pq = U^R_pq + <phi_q^R|phi_p> and the amplitude responses for one nuclear displacement.

        Returns
        -------
        float
        """
        o_, v_, o = mo_basis_bundle.o_, mo_basis_bundle.v_, mo_basis_bundle.o
        t2_tilde = 2 * t2 - t2.swapaxes(2, 3)
        dt2_dF_tilde = 2 * dt2_dF - dt2_dF.swapaxes(2, 3)

        if orbitals == 'canonical':
            #   2 N^2 [ dt^R_ia U^F_kc t~_ikac + dt~^F_klcd Ubar^R_dl t_kc
            #           + t_ia U^F_kc Ubar^R_ea t~_kice - t_ia U^F_kc Ubar^R_im t~_kmca
            #           + t_ia U^F_ac Ubar^R_em t~_imce + t_ia U^F_ec Ubar^R_em t~_imac
            #           - t_ia U^F_ki Ubar^R_em t~_kmae - t_ia U^F_km Ubar^R_em t~_kiea ]
            return 2 * N**2 * (oe.contract('ia,kc,ikac', dt1_dR, U_F[o_, v_], t2_tilde)
                               + oe.contract('klcd,dl,kc', dt2_dF_tilde, Ubar_R[v_, o_], t1)
                               # TPD Contributor - Remove
                               + oe.contract('ia,kc,ea,kice', t1, U_F[o_, v_], Ubar_R[v_, v_], t2_tilde)
                               # TPD Contributor - Remove
                               - oe.contract('ia,kc,im,kmca', t1, U_F[o_, v_], Ubar_R[o_, o_], t2_tilde)
                               # TPD Contributor - Remove
                               + oe.contract('ia,ac,em,imce', t1, U_F[v_, v_], Ubar_R[v_, o_], t2_tilde)
                               + oe.contract('ia,ec,em,imac', t1, U_F[v_, v_], Ubar_R[v_, o_], t2_tilde)
                               # TPD Contributor - Remove
                               - oe.contract('ia,ki,em,kmae', t1, U_F[o_, o_], Ubar_R[v_, o_], t2_tilde)
                               - oe.contract('ia,km,em,kiea', t1, U_F[o_, o], Ubar_R[v_, o], t2_tilde))

        #   2 N^2 [ dt^R_ia U^F_kc t~_ikac + dt~^F_ijab Ubar^R_bj t_ia - t_ia U^F_km Ubar^R_em t~_kiea ]
        return 2 * N**2 * (oe.contract('ia,kc,ikac', dt1_dR, U_F[o_, v_], t2_tilde)
                           + oe.contract('ijab,bj,ia', dt2_dF_tilde, Ubar_R[v_, o_], t1)
                           - oe.contract('ia,km,em,kiea', t1, U_F[o_, o], Ubar_R[v_, o], t2_tilde))



    @staticmethod
    def _singles_normalization_overlap(mo_basis_bundle, orbitals, N, dN_dR, t1, t2, U_F, dt1_dF):
        """Return the full-normalization terms of Im <dPsi/dR|dPsi/dF> that involve the singles (CISD).

        Parameters
        ----------
        mo_basis_bundle : types.SimpleNamespace
            MO-basis quantities from _setup_mo_basis.
        orbitals : {'non-canonical', 'canonical'}
            Orbital convention; selects the term list.
        N, dN_dR : float
            Normalization and its derivative for one nuclear displacement.
        t1, t2 : ndarray
            Singles and doubles amplitudes.
        U_F, dt1_dF : ndarray
            Orbital and singles responses to one field direction.

        Returns
        -------
        float
        """
        o_, v_ = mo_basis_bundle.o_, mo_basis_bundle.v_
        t2_tilde = 2 * t2 - t2.swapaxes(2, 3)

        if orbitals == 'canonical':
            #   2 N dN/dR [ t_ia U^F_ai + t_kc U^F_kc + t_ia dt^F_ia + t_kc U^F_cf t_kf - t_kc U^F_nk t_nc
            #               + t~_ijab U^F_bj t_ia + t_ia U^F_kc t~_ikac ]
            return 2 * N * dN_dR * (oe.contract('ia,ai', t1, U_F[v_, o_])
                                    + oe.contract('kc,kc', t1, U_F[o_, v_])
                                    + oe.contract('ia,ia', t1, dt1_dF)
                                    + oe.contract('kc,cf,kf', t1, U_F[v_, v_], t1)
                                    - oe.contract('kc,nk,nc', t1, U_F[o_, o_], t1)
                                    + oe.contract('ijab,bj,ia', t2_tilde, U_F[v_, o_], t1)
                                    + oe.contract('ia,kc,ikac', t1, U_F[o_, v_], t2_tilde))

        #   N dN/dR [ 4 t_ia U^F_ai + 2 t_ia dt^F_ia + 4 t~_ijab U^F_bj t_ia ]
        return N * dN_dR * (4 * oe.contract('ia,ai', t1, U_F[v_, o_])
                            + 2 * oe.contract('ia,ia', t1, dt1_dF)
                            + 4 * oe.contract('ijab,bj,ia', t2_tilde, U_F[v_, o_], t1))
