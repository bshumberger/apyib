"""Base class for analytic derivative calculations."""

import numpy as np
import psi4
import opt_einsum as oe
import multiprocessing as mp
from types import SimpleNamespace
from apyib.hamiltonian import Hamiltonian
from apyib.hf_wfn import hf_wfn
from apyib.utils import get_slices


def _fill_orbital_response(U_vo, A, F, D_oo, D_vv, no, nv, o, v, f_, o_, v_, imaginary, F_alpha, S_alpha,
                           solve_dependent_pairs, orbitals):
    """Assemble the full CPHF matrix U from its solved virtual-occupied block.

    Module level so it can be sent to a spawned worker.

    Parameters
    ----------
    U_vo : ndarray, shape (nv, no)
        Solved independent (virtual-occupied) block.
    A : ndarray, shape (nbf, nbf, nbf, nbf)
        Orbital Hessian, A' or A'' (see _build_cphf_kernel).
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
    imaginary : bool
        Whether U holds the imaginary part of an imaginary response.
    F_alpha : ndarray, shape (nbf, nbf)
        Skeleton derivative of the Fock matrix (imaginary part for an imaginary perturbation).
    S_alpha : ndarray, shape (nbf, nbf) or None
        Skeleton overlap derivative; None for a basis-independent perturbation.
    solve_dependent_pairs : bool
        Whether the occupied-occupied and virtual-virtual blocks are solved (frozen core or canonical orbitals).
    orbitals : {'non-canonical', 'canonical'}

    Returns
    -------
    ndarray, shape (nbf, nbf)
    """
    nbf = no + nv
    U = np.zeros((nbf, nbf), dtype=np.result_type(U_vo, F_alpha))
    U[v, o] = U_vo

    # Orthonormality U*_pq + U_qp + S_pq = 0 on the occupied-virtual block. Real: U_ia = -U_ai - S_ia. Imaginary
    # (U = i u, basis independent): -i u_ai + i u_ia = 0, so u_ia = +u_ai.
    if imaginary:
        U[o, v] = U[v, o].T
    else:
        U[o, v] = -U[v, o].T - (S_alpha[o, v] if S_alpha is not None else 0)

    if solve_dependent_pairs:
        # dF_ij/d alpha = 0 for i != j (canonical orbitals): (eps_j - eps_i) U_ij = F^alpha_ij + sum_em U_em A_iejm,
        # plus the overlap terms of a basis-dependent perturbation. A is A' or A'' as the response requires.
        B_oo = F_alpha[o, o] + oe.contract('em,iejm->ij', U[v, o], A.swapaxes(1, 2)[o, v, o, o])
        B_vv = F_alpha[v, v] + oe.contract('em,aebm->ab', U[v, o], A.swapaxes(1, 2)[v, v, v, o])
        if S_alpha is not None:
            B_oo -= oe.contract('ij,jj->ij', S_alpha[o, o], F[o, o])
            B_oo -= 0.5 * oe.contract('mn,imjn->ij', S_alpha[o, o], A.swapaxes(1, 2)[o, o, o, o])
            B_vv -= oe.contract('ab,bb->ab', S_alpha[v, v], F[v, v])
            B_vv -= 0.5 * oe.contract('mn,ambn->ab', S_alpha[o, o], A.swapaxes(1, 2)[v, o, v, o])
        U[o, o] = B_oo / D_oo
        U[v, v] = B_vv / D_vv
        # The diagonal is fixed by orthonormality alone: 2 Re U_pp = -S_pp, and the free phase Im U_pp is set to 0.
        diagonal = -0.5 * np.diag(S_alpha) if S_alpha is not None else 0.0
        U[np.diag_indices(nbf)] = diagonal

    # Non-canonical orbitals: the energy is invariant to rotations within the frozen, active-occupied, and virtual
    # blocks, so those rotations are fixed by orthonormality alone.
    if orbitals == 'non-canonical':
        for block in (f_, o_, v_):
            U[block, block] = -0.5 * S_alpha[block, block] if S_alpha is not None else 0.0

    return U


class AnalyticDerivative:
    """Base class for analytic derivative objects (Hessian, APTs, AATs).

    Performs a single RHF SCF on construction. Subclasses inherit the
    converged wavefunction and provide property-specific compute methods.

    Parameters
    ----------
    parameters : dict
        Calculation parameters (see :func:`apyib.energy.energy`).
    """

    def __init__(self, parameters):
        """Run a single RHF SCF and store the converged wavefunction.

        Parameters
        ----------
        parameters : dict
            Calculation parameters (see :func:`apyib.energy.energy`).
        """
        self.parameters = parameters
        self.H = Hamiltonian(parameters)
        self.wfn = hf_wfn(self.H)
        E_SCF, self.C = self.wfn.solve_SCF(parameters)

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

    def _build_cphf_kernel(self, m, response):
        """Build the orbital Hessian of a perturbation and invert its virtual-occupied block.

        Parameters
        ----------
        m : types.SimpleNamespace
            MO-basis quantities from _setup_mo_basis.
        response : perturbations.OrbitalResponse
            How the perturbation enters the CPHF equations.

        Returns
        -------
        types.SimpleNamespace
            ``response``; ``A``, shape (nbf, nbf, nbf, nbf), stored so that A[a, i, b, j] = s (2<ab|ij> - <ab|ji>) +
            (2<aj|ib> - <aj|bi>) with s = +1 (A', real) or -1 (A'', imaginary); and ``G``, the inverse of
            (eps_a - eps_i) delta + A[v, o, v, o], shape (nv*no, nv*no).
        """
        # A' and A'' depend only on whether the perturbation is imaginary, so each is built once per MO basis and
        # shared by every perturbation of that kind.
        orbital_hessians = m.__dict__.setdefault('orbital_hessians', {})
        if response.imaginary not in orbital_hessians:
            no, nv, o, v, ERI, F = m.no, m.nv, m.o, m.v, m.ERI, m.F
            # The U* coupling enters with U* = +U (real) or -U (imaginary); see OrbitalResponse.
            coupling_sign = -1 if response.imaginary else +1
            J_K = 2 * ERI - ERI.swapaxes(2, 3)
            A = (coupling_sign * J_K + J_K.swapaxes(1, 3)).swapaxes(1, 2)
            G = (oe.contract('ab,ij,aibj->aibj', np.eye(nv), np.eye(no),
                             F[v, v].reshape(nv, 1, nv, 1) - F[o, o].reshape(1, no, 1, no))
                 + A[v, o, v, o])
            # Inverted once so each direction's U[v, o] is one matrix product.
            orbital_hessians[response.imaginary] = (A, np.linalg.inv(G.reshape((nv * no, nv * no))))
        A, G = orbital_hessians[response.imaginary]
        return SimpleNamespace(response=response, A=A, G=G)

    def _solve_cphf(self, m, kernel, F_alpha_all, S_alpha_all=None, orbitals='non-canonical', num_processes=1):
        """Solve the CPHF equations for any number of directions of one perturbation.

        Parameters
        ----------
        m : types.SimpleNamespace
            MO-basis quantities from _setup_mo_basis.
        kernel : types.SimpleNamespace
            From _build_cphf_kernel; its response decides the real or imaginary form.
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
        response = kernel.response
        if response.basis_dependent != (S_alpha_all is not None):
            raise ValueError(f"The {response.name} is {'' if response.basis_dependent else 'not '}basis dependent, "
                             f"so S_alpha_all must {'' if response.basis_dependent else 'not '}be given.")
        if response.imaginary and response.basis_dependent:
            raise NotImplementedError(f"CPHF for an imaginary basis-dependent perturbation ({response.name} with "
                                      "field-dependent orbitals) needs its overlap terms derived first.")
        if np.iscomplexobj(m.C):
            raise ValueError("The CPHF solver assumes real reference orbitals.")

        no, nv, o, v, F = m.no, m.nv, m.o, m.v, m.F
        A, G = kernel.A, kernel.G
        F_alpha_all = np.asarray(F_alpha_all)
        S_alpha_all = None if S_alpha_all is None else np.asarray(S_alpha_all)
        npert = F_alpha_all.shape[0]

        # Right-hand side B_ai = -F^alpha_ai + S^alpha_ai eps_i + (1/2) sum_jk S^alpha_kj A'_akij (real S symmetric).
        B = -F_alpha_all[:, v, o]
        if S_alpha_all is not None:
            B = B + oe.contract('kai,ii->kai', S_alpha_all[:, v, o], F[o, o])
            B = B + 0.5 * oe.contract('kmn,amin->kai', S_alpha_all[:, o, o], A.swapaxes(1, 2)[v, o, o, o])
        U_vo_all = (G @ B.reshape(npert, nv * no).T).reshape(nv, no, npert)

        solve_dependent_pairs = self.parameters.get('freeze_core', False) is True or orbitals == 'canonical'
        D_oo = (self.wfn.eps[o] - self.wfn.eps[o].reshape(-1, 1)) + np.eye(no)
        D_vv = (self.wfn.eps[v] - self.wfn.eps[v].reshape(-1, 1)) + np.eye(nv)
        jobs = [(U_vo_all[:, :, k], A, F, D_oo, D_vv, no, nv, o, v, m.f_, m.o_, m.v_, response.imaginary,
                 F_alpha_all[k], None if S_alpha_all is None else S_alpha_all[k], solve_dependent_pairs, orbitals)
                for k in range(npert)]
        if num_processes > 1:
            with mp.get_context('spawn').Pool(processes=num_processes) as pool:
                return pool.starmap(_fill_orbital_response, jobs)
        return [_fill_orbital_response(*job) for job in jobs]
