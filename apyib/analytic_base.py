"""Base class for analytic derivative calculations."""

import numpy as np
import psi4
import opt_einsum as oe
import multiprocessing as mp
from types import SimpleNamespace
from apyib.hamiltonian import Hamiltonian
from apyib.hf_wfn import hf_wfn
from apyib.utils import get_slices
from apyib.integrals import compute_phase_space_coupling
from apyib.perturbations import FIELD_PARAMETERS, LEVI_CIVITA, ORBITAL_RESPONSE, get_field

# Smallest orbital-energy gap (E_h) allowed between a pair whose response is solved from the gap (the dependent pairs:
# every occupied-occupied and virtual-virtual pair for canonical orbitals). Those U grow as 1/gap and the analytic
# second derivatives are quadratic in U, so rounding grows as machine epsilon / gap^2: about 1e-6 at this gap, the
# accuracy at which the analytic routes are checked against finite difference. Pairs degenerate by symmetry (NH3,
# 1.6e-7) fall below it; the genuine near-degeneracies in the test molecules (H2O2 lone pairs, 1.6e-4) do not.
DEGENERACY_THRESHOLD = 1e-5



def _fill_orbital_response(U_vo, A, F, D_oo, D_vv, no, nv, o, v, f_, o_, v_, response, F_alpha, S_alpha,
                           solve_dependent_pairs, orbitals):
    """Assemble the full CPHF matrix U from its solved virtual-occupied block.

    Module level so it can be sent to a spawned worker.

    Parameters
    ----------
    U_vo : ndarray, shape (nv, no)
        Solved independent (virtual-occupied) block.
    A : ndarray, shape (nbf, nbf, nbf, nbf)
        Orbital Hessian of the response: A'_pqrs (real) or A''_pqrs (imaginary), see _build_orbital_hessian.
    F : ndarray, shape (nbf, nbf)
        Reference MO Fock matrix.
    D_oo, D_vv : ndarray
        Orbital-energy differences eps_j - eps_i (eps_b - eps_a), with ones on the diagonal.
    no, nv : int
        Numbers of occupied and virtual orbitals.
    o, v : slice
        Occupied and virtual orbitals.
    f_, o_, v_ : slice
        Frozen-core, active occupied, and virtual orbitals.
    response : perturbations.OrbitalResponse
        Whether the perturbation is imaginary (U holds the imaginary part) and whether it moves the basis.
    F_alpha : ndarray, shape (nbf, nbf)
        Skeleton derivative of the Fock matrix (imaginary part for an imaginary perturbation).
    S_alpha : ndarray, shape (nbf, nbf) or None
        Skeleton overlap derivative; required for a basis-dependent perturbation, None otherwise.
    solve_dependent_pairs : bool
        Whether the occupied-occupied and virtual-virtual blocks are solved (frozen core or canonical orbitals).
    orbitals : {'non-canonical', 'canonical'}

    Returns
    -------
    ndarray, shape (nbf, nbf)

    Raises
    ------
    ValueError
        If S_alpha is given for a basis-independent perturbation or missing for a basis-dependent one.
    NotImplementedError
        For an imaginary basis-dependent perturbation (GIAOs), whose orthonormality, dependent-pair and non-canonical
        forms are not yet derived; each real-form expression below would give a wrong answer for it.
    """
    if response.basis_dependent != (S_alpha is not None):
        raise ValueError(f"The {response.name} is {'' if response.basis_dependent else 'not '}basis dependent, "
                         f"so S_alpha must {'' if response.basis_dependent else 'not '}be given.")
    if response.imaginary and response.basis_dependent:
        raise NotImplementedError(f"The orbital response of an imaginary basis-dependent perturbation "
                                  f"({response.name} with field-dependent orbitals) is not yet derived.")
    nbf = no + nv
    U = np.zeros((nbf, nbf), dtype=np.result_type(U_vo, F_alpha))
    U[v, o] = U_vo

    # Orthonormality U*_pq + U_qp + S_pq = 0 on the occupied-virtual block, U = i u for an imaginary perturbation:
    #   real, basis independent:       U_ia = -U_ai
    #   real, basis dependent:         U_ia = -U_ai - S_ia
    #   imaginary, basis independent:  u_ia = +u_ai
    if response.imaginary:
        U[o, v] = U[v, o].T
    elif response.basis_dependent:
        U[o, v] = -U[v, o].T - S_alpha[o, v]
    else:
        U[o, v] = -U[v, o].T

    if solve_dependent_pairs:
        # dF_pq/d alpha = 0 for p != q in the same block (canonical orbitals), with A' or A'' as the response requires:
        #   (eps_j - eps_i) U_ij = F^alpha_ij + sum_em U_em A_iejm [- S^alpha_ij eps_j - (1/2) sum_mn S^alpha_mn A'_imjn]
        #   (eps_b - eps_a) U_ab = F^alpha_ab + sum_em U_em A_aebm [- S^alpha_ab eps_b - (1/2) sum_mn S^alpha_mn A'_ambn]
        # the bracketed overlap terms for a basis-dependent perturbation only.
        if response.basis_dependent:
            # Real here (the imaginary case raised above), so the orbital Hessian is A', as the overlap terms need.
            A_prime = A
            U[o, o] = (F_alpha[o, o] + oe.contract('em,iejm->ij', U[v, o], A[o, v, o, o])
                       - oe.contract('ij,jj->ij', S_alpha[o, o], F[o, o])
                       - 0.5 * oe.contract('mn,imjn->ij', S_alpha[o, o], A_prime[o, o, o, o])) / D_oo
            U[v, v] = (F_alpha[v, v] + oe.contract('em,aebm->ab', U[v, o], A[v, v, v, o])
                       - oe.contract('ab,bb->ab', S_alpha[v, v], F[v, v])
                       - 0.5 * oe.contract('mn,ambn->ab', S_alpha[o, o], A_prime[v, o, v, o])) / D_vv
        else:
            U[o, o] = (F_alpha[o, o] + oe.contract('em,iejm->ij', U[v, o], A[o, v, o, o])) / D_oo
            U[v, v] = (F_alpha[v, v] + oe.contract('em,aebm->ab', U[v, o], A[v, v, v, o])) / D_vv
        # The diagonal is fixed by orthonormality alone: 2 Re U_pp = -S_pp, and the free phase Im U_pp is set to 0.
        U[np.diag_indices(nbf)] = -0.5 * np.diag(S_alpha) if response.basis_dependent else 0.0

    # Non-canonical orbitals: the energy is invariant to rotations within the frozen, active-occupied, and virtual
    # blocks, so those rotations are fixed by orthonormality alone:
    #   basis dependent:    U_pq = -(1/2) S^alpha_pq
    #   basis independent:  U_pq = 0
    if orbitals == 'non-canonical':
        for block in (f_, o_, v_):
            U[block, block] = -0.5 * S_alpha[block, block] if response.basis_dependent else 0.0

    return U


class AnalyticDerivative:
    """Base class for analytic derivative objects (Hessian, APTs, AATs).

    Performs a single RHF SCF on construction. Subclasses inherit the
    converged wavefunction and provide property-specific compute methods.

    Parameters
    ----------
    parameters : dict
        Calculation parameters (see apyib.energy.energy).
    """

    def __init__(self, parameters):
        self.parameters = parameters
        self.H = Hamiltonian(parameters)
        self.wfn = hf_wfn(self.H)
        E_SCF, self.C = self.wfn.solve_SCF(parameters)

    def _check_zero_field_and_momentum(self, derivative):
        """Raise if a field or the nuclear momentum is switched on.

        Parameters
        ----------
        derivative : perturbations.EnergyDerivative
            The derivative being computed, named in the error.

        Raises
        ------
        ValueError
            If any field (perturbations.FIELD_PARAMETERS) or the nuclear momentum is nonzero.

        Notes
        -----
        The analytic derivatives are taken at zero field and zero nuclear momentum, where the skeleton derivatives of
        hamiltonian.py are the full ones. A field or momentum left out of the parameters is zero.
        """
        nonzero = [key for key in FIELD_PARAMETERS if np.any(get_field(self.parameters, key))]
        if self.parameters.get('P_nuc') is not None and np.any(np.asarray(self.parameters['P_nuc'], dtype=float)):
            nonzero.append('P_nuc')
        if nonzero:
            raise ValueError(f"{derivative.name}: the analytic derivatives are taken at zero field and zero "
                             f"nuclear momentum, but {nonzero[0]} is nonzero.")

    def _check_no_giao(self, derivative):
        """Raise for a magnetic-field derivative with GIAOs.

        Parameters
        ----------
        derivative : perturbations.EnergyDerivative
            The derivative being computed, named in the error.

        Raises
        ------
        NotImplementedError
            If the derivative steps the magnetic field and parameters['magnetic_gauge_origin'] is 'GIAO'.
        """
        if 'F_mag' in derivative.stepped_parameters and self.parameters.get('magnetic_gauge_origin') == 'GIAO':
            raise NotImplementedError(f"{derivative.name}: GIAOs (field-dependent orbitals) need the field derivatives "
                                      "of the overlap and integrals, which Psi4 does not provide.")

    @staticmethod
    def _skeleton_energy_derivative(o, eps, h_X, S_X=None, ERI_X=None):
        """The skeleton part of an RHF energy derivative, from integral derivatives of any order.

        Parameters
        ----------
        o : slice
            The occupied orbitals.
        eps : ndarray, shape (nbf,)
            Orbital energies.
        h_X : ndarray, shape (no, no)
            Derivative of the one-electron Hamiltonian, occupied block.
        S_X : ndarray, shape (no, no), optional
            Derivative of the overlap; None for a perturbation that does not move the basis.
        ERI_X : ndarray, shape (no, no, no, no), optional
            Derivative of <ij|kl>; None for a perturbation that does not move the basis.

        Returns
        -------
        float
            2 sum_i h^X_ii + sum_ij (2<ij|ij>^X - <ij|ji>^X) - 2 sum_i eps_i S^X_ii.

        Notes
        -----
        X is one perturbation x for the first derivative, where this is the whole electronic part, and a pair xy for the
        second derivative, where the orbital-response terms are added to it.
        """
        #   dE^x      = 2 sum_i h^x_ii  + sum_ij (2<ij|ij>^x  - <ij|ji>^x)  - 2 sum_i eps_i S^x_ii  + dE_nuc^x
        #   d2E^{xy}  = 2 sum_i h^xy_ii + sum_ij (2<ij|ij>^xy - <ij|ji>^xy) - 2 sum_i eps_i S^xy_ii + (response terms)
        return (2 * oe.contract('ii->', h_X)
                + (0.0 if ERI_X is None else oe.contract('ijij->', 2 * ERI_X - ERI_X.swapaxes(2, 3)))
                - (0.0 if S_X is None else 2 * oe.contract('ii,i->', S_X, eps[o])))

    def _setup_mo_basis(self):
        """Build the MO-basis quantities shared by all compute methods.

        Returns
        -------
        types.SimpleNamespace
            Attributes: ``C``, ``nbf``, ``no``, ``nv``, ``C_list``,
            ``I_list``, ``f_``, ``o_``, ``v_``, ``t_``, ``o``, ``v``,
            ``t``, ``C_p4``, ``natom``, ``atoms``, ``h``, ``ERI``, ``F``,
            ``mints``.
        """
        C = self.C
        nbf = self.wfn.nbf
        no = self.wfn.ndocc
        nv = nbf - no

        C_list, I_list = get_slices(self.parameters, self.wfn)
        f_ = C_list[0]
        o_ = C_list[1]
        v_ = C_list[2]
        t_ = C_list[3]

        o = slice(0, no)
        v = slice(no, nbf)
        t = slice(0, nbf)

        C_p4 = psi4.core.Matrix.from_array(C)
        natom = self.H.molecule.natom()
        atoms = np.arange(0, natom)

        # Core one-electron Hamiltonian (kinetic + nuclear attraction) in the MO basis.
        h = oe.contract('mp,mn,nq->pq', np.conjugate(C), self.H.T + self.H.V, C)

        # Transform the two-electron integrals from AO to MO, one index at a time
        # so each quarter-transform is O(N^5) rather than a single O(N^8) contraction.
        ERI = oe.contract('mnlg,gs->mnls', self.H.ERI, C)
        ERI = oe.contract('mnls,lr->mnrs', ERI, np.conjugate(C))
        ERI = oe.contract('nq,mnrs->mqrs', C, ERI)
        ERI = oe.contract('mp,mqrs->pqrs', np.conjugate(C), ERI)
        ERI = ERI.swapaxes(1, 2)  # chemist (pr|qs) -> physicist/Dirac <pq|rs>

        # MO Fock matrix: F = h + sum_i (2<pi|qi> - <pi|iq>), the closed-shell
        # Coulomb (2J) minus exchange (K) contraction over occupied orbitals.
        F = h + oe.contract('piqi->pq', 2 * ERI[:, o, :, o] - ERI.swapaxes(2, 3)[:, o, :, o])

        mints = psi4.core.MintsHelper(self.H.basis_set)

        return SimpleNamespace(
            C=C, nbf=nbf, no=no, nv=nv,
            C_list=C_list, I_list=I_list,
            f_=f_, o_=o_, v_=v_, t_=t_,
            o=o, v=v, t=t,
            C_p4=C_p4, natom=natom, atoms=atoms,
            h=h, ERI=ERI, F=F, mints=mints,
        )

    def _build_orbital_hessian(self, mo_basis_bundle, response):
        """Build the orbital Hessian of a perturbation and invert its virtual-occupied block.

        Parameters
        ----------
        mo_basis_bundle : types.SimpleNamespace
            MO-basis quantities from _setup_mo_basis.
        response : perturbations.OrbitalResponse
            How the perturbation enters the CPHF equations.

        Returns
        -------
        types.SimpleNamespace
            ``response``; ``A``, shape (nbf, nbf, nbf, nbf), the orbital Hessian A'_pqrs (real) or A''_pqrs
            (imaginary), its virtual pair a, b and occupied pair i, j extended to all orbitals; and ``G_inverse``, shape
            (nv*no, nv*no), the inverse of G_abij = (eps_b - eps_j) delta_ab delta_ij + A_abij with rows (a, i) and
            columns (b, j).
        """
        # A' and A'' depend only on whether the perturbation is imaginary, so each is built once per MO basis and
        # shared by every perturbation of that kind.
        orbital_hessians = mo_basis_bundle.__dict__.setdefault('orbital_hessians', {})
        if response.imaginary not in orbital_hessians:
            no, nv, o, v = mo_basis_bundle.no, mo_basis_bundle.nv, mo_basis_bundle.o, mo_basis_bundle.v
            ERI, eps = mo_basis_bundle.ERI, self.wfn.eps  # ERI[p, q, r, s] = <pq|rs>
            #   real:       A'_pqrs  = 2<pq|rs> - <pq|sr> + 2<ps|rq> - <ps|qr>
            #   imaginary:  A''_pqrs = 2<ps|rq> - <ps|qr> - 2<pq|rs> + <pq|sr>
            if response.imaginary:
                A = (2 * ERI.transpose(0, 3, 2, 1) - ERI.transpose(0, 2, 3, 1)
                     - 2 * ERI + ERI.swapaxes(2, 3))
            else:
                A = (2 * ERI - ERI.swapaxes(2, 3)
                     + 2 * ERI.transpose(0, 3, 2, 1) - ERI.transpose(0, 2, 3, 1))
            #   G_abij = (eps_b - eps_j) delta_ab delta_ij + A_abij
            G = (oe.contract('ab,ij,bj->abij', np.eye(nv), np.eye(no), eps[v].reshape(-1, 1) - eps[o])
                 + A[v, v, o, o])
            # Inverted once, as a matrix with rows (a, i) and columns (b, j): each direction's U[v, o] is one product.
            G_matrix = G.transpose(0, 2, 1, 3).reshape(nv * no, nv * no)
            orbital_hessians[response.imaginary] = (A, np.linalg.inv(G_matrix))
        A, G_inverse = orbital_hessians[response.imaginary]
        return SimpleNamespace(response=response, A=A, G_inverse=G_inverse)

    def _solve_cphf(self, mo_basis_bundle, orbital_hessian, F_alpha_all, S_alpha_all=None, orbitals='non-canonical',
                    num_processes=1):
        """Solve the CPHF equations for any number of directions of one perturbation.

        Parameters
        ----------
        mo_basis_bundle : types.SimpleNamespace
            MO-basis quantities from _setup_mo_basis.
        orbital_hessian : types.SimpleNamespace
            From _build_orbital_hessian; its response decides the real or imaginary form.
        F_alpha_all : ndarray, shape (npert, nbf, nbf)
            Skeleton derivatives of the MO Fock matrix, one per direction (imaginary parts for an imaginary
            perturbation).
        S_alpha_all : ndarray, shape (npert, nbf, nbf), optional
            Skeleton MO overlap derivatives. Required for a basis-dependent perturbation and refused otherwise.
        orbitals : {'non-canonical', 'canonical'}, optional
            Default 'non-canonical'.
        num_processes : int, optional
            1 (default) assembles the U matrices here; more uses spawned workers.

        Returns
        -------
        list of ndarray, each shape (nbf, nbf)
            U[p, q], the response of MO q along MO p, one per direction.

        Raises
        ------
        ValueError
            If S_alpha_all is given for a basis-independent perturbation or missing for a basis-dependent one, or the
            reference orbitals are complex (the real and imaginary forms both assume a real reference).
        NotImplementedError
            For an imaginary basis-dependent perturbation (GIAOs): its overlap terms are not yet derived.
        """
        response = orbital_hessian.response
        if response.basis_dependent != (S_alpha_all is not None):
            raise ValueError(f"The {response.name} is {'' if response.basis_dependent else 'not '}basis dependent, "
                             f"so S_alpha_all must {'' if response.basis_dependent else 'not '}be given.")
        if response.imaginary and response.basis_dependent:
            raise NotImplementedError(f"CPHF for an imaginary basis-dependent perturbation ({response.name} with "
                                      "field-dependent orbitals) needs its overlap terms derived first.")
        if np.iscomplexobj(mo_basis_bundle.C):
            raise ValueError("The CPHF solver assumes real reference orbitals.")

        no, nv, o, v = mo_basis_bundle.no, mo_basis_bundle.nv, mo_basis_bundle.o, mo_basis_bundle.v
        F, ERI, eps = mo_basis_bundle.F, mo_basis_bundle.ERI, self.wfn.eps  # ERI[p, q, r, s] = <pq|rs>
        A = orbital_hessian.A
        F_alpha_all = np.asarray(F_alpha_all)
        S_alpha_all = None if S_alpha_all is None else np.asarray(S_alpha_all)
        npert = F_alpha_all.shape[0]

        # One right-hand side per direction n:
        #   B_ai = -F^alpha_ai + S^alpha_ai eps_i + sum_jk S^alpha_jk (2<ak|ij> - <ak|ji>)
        if S_alpha_all is None:
            B = -F_alpha_all[:, v, o]
        else:
            B = (-F_alpha_all[:, v, o]
                 + oe.contract('nai,i->nai', S_alpha_all[:, v, o], eps[o])
                 + oe.contract('njk,akij->nai', S_alpha_all[:, o, o],
                               2 * ERI[v, o, o, o] - ERI[v, o, o, o].swapaxes(2, 3)))
        #   sum_bj G_abij U_bj = B_ai  ->  U_ai = sum_bj (G^-1)_(ai),(bj) B_bj
        U_vo_all = (orbital_hessian.G_inverse @ B.reshape(npert, nv * no).T).reshape(nv, no, npert)

        solve_dependent_pairs = self.parameters.get('freeze_core', False) is True or orbitals == 'canonical'
        if solve_dependent_pairs:
            self._check_dependent_pair_gaps(mo_basis_bundle, orbitals)
        D_oo = (self.wfn.eps[o] - self.wfn.eps[o].reshape(-1, 1)) + np.eye(no)
        D_vv = (self.wfn.eps[v] - self.wfn.eps[v].reshape(-1, 1)) + np.eye(nv)
        frozen, active_occupied, active_virtual = mo_basis_bundle.f_, mo_basis_bundle.o_, mo_basis_bundle.v_
        jobs = [(U_vo_all[:, :, k], A, F, D_oo, D_vv, no, nv, o, v, frozen, active_occupied, active_virtual,
                 response, F_alpha_all[k], None if S_alpha_all is None else S_alpha_all[k],
                 solve_dependent_pairs, orbitals)
                for k in range(npert)]
        if num_processes > 1:
            with mp.get_context('spawn').Pool(processes=num_processes) as pool:
                return pool.starmap(_fill_orbital_response, jobs)
        return [_fill_orbital_response(*job) for job in jobs]

    def _check_dependent_pair_gaps(self, mo_basis_bundle, orbitals):
        """Raise if a dependent pair kept in the orbital response is (nearly) degenerate.

        Parameters
        ----------
        mo_basis_bundle : types.SimpleNamespace
            MO-basis quantities from _setup_mo_basis.
        orbitals : {'non-canonical', 'canonical'}
            Canonical orbitals keep every occupied-occupied and virtual-virtual pair; non-canonical orbitals keep only
            the pairs between the frozen-core and active occupied blocks.

        Raises
        ------
        ValueError
            If a kept pair is closer in energy than DEGENERACY_THRESHOLD: its response is undefined for an exact
            degeneracy and, near one, too large for the rounding in the second derivatives to cancel.
        """
        block = np.zeros(mo_basis_bundle.nbf, dtype=int)
        for label, orbital_block in enumerate((mo_basis_bundle.f_, mo_basis_bundle.o_, mo_basis_bundle.v_)):
            block[orbital_block] = label
        for space, name in ((mo_basis_bundle.o, 'occupied'), (mo_basis_bundle.v, 'virtual')):
            eps, labels = self.wfn.eps[space], block[space]
            kept = ~np.eye(len(eps), dtype=bool)
            if orbitals == 'non-canonical':
                kept &= labels.reshape(-1, 1) != labels.reshape(1, -1)
            gaps = np.abs(eps.reshape(-1, 1) - eps.reshape(1, -1))
            if np.any(gaps[kept] < DEGENERACY_THRESHOLD):
                raise ValueError(f"Two {name} orbitals are {np.min(gaps[kept]):.1e} E_h apart, below the "
                                 f"degeneracy threshold {DEGENERACY_THRESHOLD:.0e}: their {orbitals} response is not "
                                 "defined. Use orbitals='non-canonical'.")

    def _skeleton_derivatives(self, mo_basis_bundle, key, atom=None, origin=None):
        """Derivatives of the Hamiltonian with the MO coefficients held fixed, for the three directions of a perturbation.

        Parameters
        ----------
        mo_basis_bundle : types.SimpleNamespace
            MO-basis quantities from _setup_mo_basis.
        key : str
            A key of perturbations.ORBITAL_RESPONSE.
        atom : int, optional
            The atom, for the per-atom perturbations 'geom' and 'P_nuc'.
        origin : array_like, shape (3,), optional
            Gauge origin of the magnetic dipole (bohr), for 'F_mag'. Default: the coordinate origin, as hamiltonian.py.

        Returns
        -------
        types.SimpleNamespace
            ``response``, the perturbations.OrbitalResponse; ``F``, shape (3, nbf, nbf), the skeleton Fock derivative,
            dH/d alpha in the MO basis (its imaginary part for an imaginary perturbation); and, for a basis-dependent
            perturbation, ``h`` (one-electron part of F), ``S`` (overlap), ``ERI`` (list of three <pq|rs>^alpha), and
            ``half_S`` (<d p/d alpha|q>, Psi4's 'LEFT' half-derivative overlap, the derivative on the bra). These
            are None otherwise.

        Notes
        -----
        The signs are those of hamiltonian.py: dH/dE = -mu (Psi4's ao_dipole, which carries the electron charge);
        Im dH/dB = +(1/2)(L + eps R_O nabla), with L Psi4's ao_angular_momentum, = -<r x nabla>; Im dH/dA = -nabla;
        Im dH/dP_A = -Gamma_A / M_A.
        """
        if key not in ORBITAL_RESPONSE:
            raise ValueError(f"No skeleton derivatives for {key!r}.")
        response = ORBITAL_RESPONSE[key]
        if (atom is None) == (key in ('geom', 'P_nuc')):
            raise ValueError(f"The {response.name} {'needs' if atom is None else 'takes no'} atom.")
        if origin is not None and key != 'F_mag':
            raise ValueError(f"A gauge origin applies only to the magnetic field, not the {response.name}.")
        C, o = mo_basis_bundle.C, mo_basis_bundle.o

        def to_mo(X):
            return oe.contract('mp,mn,nq->pq', C, X, C)

        skeleton = SimpleNamespace(response=response, h=None, S=None, ERI=None, half_S=None)
        if key == 'geom':
            mints, C_p4 = mo_basis_bundle.mints, mo_basis_bundle.C_p4
            T = mints.mo_oei_deriv1('KINETIC', atom, C_p4, C_p4)
            V = mints.mo_oei_deriv1('POTENTIAL', atom, C_p4, C_p4)
            S = mints.mo_oei_deriv1('OVERLAP', atom, C_p4, C_p4)
            ERI = mints.mo_tei_deriv1(atom, C_p4, C_p4, C_p4, C_p4)
            half_S = mints.mo_overlap_half_deriv1('LEFT', atom, C_p4, C_p4)
            skeleton.h = np.array([T[a].np + V[a].np for a in range(3)])
            skeleton.S = np.array([S[a].np for a in range(3)])
            skeleton.ERI = [ERI[a].np.swapaxes(1, 2) for a in range(3)]  # (pr|qs) -> <pq|rs>
            skeleton.half_S = np.array([half_S[a].np for a in range(3)])
            #   F^alpha_pq = h^alpha_pq + sum_i (2<pi|qi>^alpha - <pi|iq>^alpha)
            skeleton.F = np.array([skeleton.h[a]
                                   + oe.contract('piqi->pq', 2 * g[:, o, :, o] - g.swapaxes(2, 3)[:, o, :, o])
                                   for a, g in enumerate(skeleton.ERI)])
        elif key == 'F_el':
            dipole = mo_basis_bundle.mints.ao_dipole()
            #   F^E_beta_pq = -mu_pq,beta
            skeleton.F = np.array([to_mo(-dipole[a].np) for a in range(3)])
        elif key == 'F_mag':
            R_O = np.zeros(3) if origin is None else np.asarray(origin, dtype=float)
            L = mo_basis_bundle.mints.ao_angular_momentum()
            nabla = mo_basis_bundle.mints.ao_nabla()
            #   Im F^B_beta_pq = (1/2) (L_beta + sum_gd eps_bgd R_O,g nabla_d)_pq
            skeleton.F = np.array([to_mo(0.5 * (L[b].np + sum(LEVI_CIVITA[b, g, d] * R_O[g] * nabla[d].np
                                                            for g in range(3) for d in range(3))))
                                   for b in range(3)])
        elif key == 'F_mom':
            nabla = mo_basis_bundle.mints.ao_nabla()
            #   Im F^A_alpha_pq = -nabla_pq,alpha
            skeleton.F = np.array([to_mo(-nabla[a].np) for a in range(3)])
        elif key == 'P_nuc':
            # Gamma at P = 0; built once, since the grid is the expensive part.
            if getattr(self, 'phase_space_coupling', None) is None:
                self.phase_space_coupling = compute_phase_space_coupling(self.parameters, self.H.molecule,
                                                                         self.H.basis_set, self.H.S)
            coupling = self.phase_space_coupling
            #   Im F^P_lambda,alpha_pq = -Gamma_lambda,alpha,pq / M_lambda
            skeleton.F = np.array([to_mo(-coupling.Gamma[atom, a] / coupling.masses[atom]) for a in range(3)])
        return skeleton

    def _fock_derivative(self, mo_basis_bundle, orbital_hessian, U, F_alpha, S_alpha=None):
        """Total derivative of the MO Fock matrix along one direction, from its CPHF response.

        Parameters
        ----------
        mo_basis_bundle : types.SimpleNamespace
            MO-basis quantities from _setup_mo_basis.
        orbital_hessian : types.SimpleNamespace
            From _build_orbital_hessian, for the perturbation U responds to.
        U : ndarray, shape (nbf, nbf)
            CPHF response from _solve_cphf (imaginary part for an imaginary perturbation).
        F_alpha : ndarray, shape (nbf, nbf)
            Skeleton Fock derivative from _skeleton_derivatives.
        S_alpha : ndarray, shape (nbf, nbf), optional
            Skeleton overlap derivative; required for a basis-dependent perturbation.

        Returns
        -------
        ndarray, shape (nbf, nbf)
            dF_pq/d alpha (imaginary part for an imaginary perturbation). The occupied-virtual blocks are zero: the CPHF
            equations are dF_ai/d alpha = 0.

        Raises
        ------
        ValueError
            If S_alpha is given for a basis-independent perturbation or missing for a basis-dependent one.
        NotImplementedError
            For an imaginary basis-dependent perturbation (GIAOs): its overlap terms are not yet derived.

        Notes
        -----
        dF_pq = F^alpha_pq + U_pq eps_p + U*_qp eps_q + sum_rk [U*_rk (2<pr|qk> - <pr|kq>) + U_rk (2<pk|qr> - <pk|rq>)],
        k occupied. With orthonormality the occupied part of the sum over r becomes -(1/2) sum S^alpha_mn A'_imjn, and
        the virtual part sum_em U_em A_iejm, which is the form evaluated here.
        """
        response = orbital_hessian.response
        if response.basis_dependent != (S_alpha is not None):
            raise ValueError(f"The {response.name} is {'' if response.basis_dependent else 'not '}basis "
                             f"dependent, so S_alpha must {'' if response.basis_dependent else 'not '}be given.")
        if response.imaginary and response.basis_dependent:
            raise NotImplementedError(f"The Fock derivative of an imaginary basis-dependent perturbation "
                                      f"({response.name} with field-dependent orbitals) is not yet derived.")
        o, v, A, eps = mo_basis_bundle.o, mo_basis_bundle.v, orbital_hessian.A, self.wfn.eps
        # U* = +U (real) or -U (imaginary).
        conjugate_sign = -1 if response.imaginary else +1
        #   dF_ij = F^alpha_ij + U_ij eps_i + U*_ji eps_j + sum_em U_em A_iejm [- (1/2) sum_mn S^alpha_mn A'_imjn]
        #   dF_ab = F^alpha_ab + U_ab eps_a + U*_ba eps_b + sum_em U_em A_aebm [- (1/2) sum_mn S^alpha_mn A'_ambn]
        #   dF_ai = dF_ia = 0
        # the bracketed overlap terms for a basis-dependent perturbation only.
        dF = np.zeros((mo_basis_bundle.nbf, mo_basis_bundle.nbf), dtype=np.result_type(U, F_alpha))
        dF[o, o] = (F_alpha[o, o] + U[o, o] * eps[o].reshape(-1, 1) + conjugate_sign * U[o, o].T * eps[o]
                    + oe.contract('em,iejm->ij', U[v, o], A[o, v, o, o]))
        dF[v, v] = (F_alpha[v, v] + U[v, v] * eps[v].reshape(-1, 1) + conjugate_sign * U[v, v].T * eps[v]
                    + oe.contract('em,aebm->ab', U[v, o], A[v, v, v, o]))
        if response.basis_dependent:
            # Real here (the imaginary case raised above), so the orbital Hessian is A', as the overlap terms need.
            A_prime = A
            dF[o, o] -= 0.5 * oe.contract('mn,imjn->ij', S_alpha[o, o], A_prime[o, o, o, o])
            dF[v, v] -= 0.5 * oe.contract('mn,ambn->ab', S_alpha[o, o], A_prime[v, o, v, o])
        return dF

    def _eri_derivative(self, mo_basis_bundle, orbital_hessian, U, ERI_alpha=None):
        """Total derivative of the MO two-electron integrals <pq|rs> along one direction.

        Parameters
        ----------
        mo_basis_bundle : types.SimpleNamespace
            MO-basis quantities from _setup_mo_basis.
        orbital_hessian : types.SimpleNamespace
            From _build_orbital_hessian, for the perturbation U responds to.
        U : ndarray, shape (nbf, nbf)
            CPHF response from _solve_cphf (imaginary part for an imaginary perturbation).
        ERI_alpha : ndarray, shape (nbf, nbf, nbf, nbf), optional
            Skeleton derivative <pq|rs>^alpha; required for a basis-dependent perturbation.

        Returns
        -------
        ndarray, shape (nbf, nbf, nbf, nbf)
            d<pq|rs>/d alpha (imaginary part for an imaginary perturbation).

        Notes
        -----
        d<pq|rs> = <pq|rs>^alpha + sum_t [U*_tp <tq|rs> + U*_tq <pt|rs> + U_tr <pq|ts> + U_ts <pq|rt>]: the bra orbitals
        enter conjugated.
        """
        response = orbital_hessian.response
        if response.basis_dependent != (ERI_alpha is not None):
            raise ValueError(f"The {response.name} is {'' if response.basis_dependent else 'not '}basis "
                             f"dependent, so ERI_alpha must {'' if response.basis_dependent else 'not '}be given.")
        ERI = mo_basis_bundle.ERI  # ERI[p, q, r, s] = <pq|rs>
        # U* = +U (real) or -U (imaginary).
        conjugate_sign = -1 if response.imaginary else +1
        #   d<pq|rs> = <pq|rs>^alpha + sum_t (U*_tp <tq|rs> + U*_tq <pt|rs> + U_tr <pq|ts> + U_ts <pq|rt>)
        return ((0.0 if ERI_alpha is None else ERI_alpha)
                + conjugate_sign * oe.contract('tp,tqrs->pqrs', U, ERI)
                + conjugate_sign * oe.contract('tq,ptrs->pqrs', U, ERI)
                + oe.contract('tr,pqts->pqrs', U, ERI) + oe.contract('ts,pqrt->pqrs', U, ERI))
