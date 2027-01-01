"""Contains the analytic second derivatives of the RHF energy."""

from types import SimpleNamespace

import numpy as np
import opt_einsum as oe
import psi4
from apyib.analytic_base import AnalyticDerivative
from apyib.integrals import compute_nuclear_masses
from apyib.perturbations import (EnergyDerivative, LEVI_CIVITA, ORBITAL_RESPONSE, PER_ATOM_PARAMETERS,
                                 compute_magnetic_gauge_origin)

# Pairs of imaginary perturbations whose skeleton second derivative contains a term the Hamiltonian of hamiltonian.py
# leaves out, so an analytic value would describe a different Hamiltonian from the finite-difference one: the
# diamagnetic terms, quadratic in the magnetic field and the vector potential, and the coupling of Gamma to the vector
# potential, which is not derived (general_hessian_theory.tex, One-Electron Skeleton Derivatives).
OMITTED_SKELETON_PAIRS = {frozenset({'F_mag'}): 'the diamagnetic term (1/8)|H x r|^2',
                          frozenset({'F_mom'}): 'the diamagnetic term (1/2)|A|^2',
                          frozenset({'F_mag', 'F_mom'}): 'the diamagnetic cross term A.(H x r)/2',
                          frozenset({'P_nuc', 'F_mom'}): 'the coupling of Gamma to the vector potential'}

# Parameters that must be zero: the derivatives are taken at zero field and zero nuclear momentum, where the skeleton
# second derivatives below are the full ones.
FIELD_PARAMETERS = ('F_el', 'F_mag', 'F_mom', 'P_nuc')


class EnergyHessian(AnalyticDerivative):
    """Analytic second derivative of the RHF energy with respect to two perturbations.

    Attributes
    ----------
    parameters : dict
        Calculation parameters.
    H : Hamiltonian
        The Hamiltonian at the reference geometry.
    wfn : hf_wfn
        The converged RHF wavefunction.

    Notes
    -----
    The analytic counterpart of fin_diff.compute_energy_derivative: both take an EnergyDerivative from
    perturbations.py, which names the two perturbations and the sign. HESSIAN gives d2E/dR dR; LENGTH_GAUGE_APT gives
    -d2E/dR dF, the length-gauge APT. The result is the derivative of the total energy, so it includes the nuclear part:
    the nuclear repulsion for the Hessian, -mu^n.F for the APT, P^2/2M for the momentum Hessian, -m^n.B for the
    phase-space AAT.

    The pairs follow general_hessian_theory.tex, Sec. 1.2. Two real perturbations (nuclear position, electric field)
    and two imaginary ones (nuclear momentum, magnetic field) share one formula, written in real arithmetic, with the
    imaginary parts of U, F and S for an imaginary pair; only the coupling of the responses on different occupied
    orbitals differs, 4<pq|ij> - <pq|ji> - <pj|qi> for a real pair (eq:d2E_real) and <pq|ji> - <pj|qi> for an imaginary
    pair (eq:d2E_imaginary). The formula keeps the overlap and two-electron terms, so it holds whether or not either
    perturbation is basis dependent; GIAOs would enter through those terms, but Psi4 has no GIAO integrals, so they
    raise. For a real and an imaginary perturbation the electronic part vanishes identically (eq:d2E_real_imaginary)
    and only the nuclear part remains. The energy of an RHF wavefunction does not depend on a frozen core, so neither
    does this result.
    """

    def compute_hessian(self, derivative, orbitals='non-canonical'):
        """Compute an analytic second derivative of the RHF energy.

        Parameters
        ----------
        derivative : perturbations.EnergyDerivative
            Two stepped parameters and the sign multiplying the energy derivative.
        orbitals : {'non-canonical', 'canonical'}, optional
            Choice of the dependent orbital response pairs (default 'non-canonical'). The result does not depend on it.

        Returns
        -------
        ndarray, shape (n_x, n_y)
            sign * d2E/dx dy, indexed like the finite-difference result: 3*natom components for 'geom' and 'P_nuc', 3
            field directions for 'F_el', 'F_mag' and 'F_mom'.

        Raises
        ------
        ValueError
            If the derivative is not a second derivative, a field or nuclear momentum is switched on, or orbitals is
            not recognized.
        NotImplementedError
            For GIAOs (parameters['magnetic_gauge_origin'] == 'GIAO'), and for the imaginary pairs whose skeleton
            second derivative the Hamiltonian leaves out (OMITTED_SKELETON_PAIRS).
        """
        if not isinstance(derivative, EnergyDerivative) or len(derivative.stepped_parameters) != 2:
            raise ValueError("EnergyHessian computes second derivatives; pass an EnergyDerivative stepping two "
                             "parameters, e.g. perturbations.HESSIAN.")
        key_x, key_y = derivative.stepped_parameters
        if 'F_mag' in (key_x, key_y) and self.parameters.get('magnetic_gauge_origin') == 'GIAO':
            raise NotImplementedError(f"{derivative.name}: GIAOs (field-dependent orbitals) need the field derivatives "
                                      "of the overlap and integrals, which Psi4 does not provide.")
        omitted = OMITTED_SKELETON_PAIRS.get(frozenset({key_x, key_y}))
        if omitted is not None:
            raise NotImplementedError(f"{derivative.name}: the Hamiltonian of hamiltonian.py leaves out {omitted}, "
                                      "which this second derivative needs.")
        for key in FIELD_PARAMETERS:
            if np.any(np.asarray(self.parameters.get(key, 0.0)) != 0):
                raise ValueError(f"{derivative.name}: the analytic second derivatives are taken at zero field and "
                                 f"zero nuclear momentum, but {key} is nonzero.")
        if orbitals not in ('non-canonical', 'canonical'):
            raise ValueError(f"orbitals must be 'non-canonical' or 'canonical', not {orbitals!r}.")

        imaginary_x, imaginary_y = ORBITAL_RESPONSE[key_x].imaginary, ORBITAL_RESPONSE[key_y].imaginary
        if imaginary_x != imaginary_y:
            # eq:d2E_real_imaginary: every electronic term pairs with its negative, whatever the basis dependence.
            return derivative.sign * self._nuclear_second_derivative(key_x, key_y)

        mo_basis_bundle = self._setup_mo_basis()
        o, eps = mo_basis_bundle.o, self.wfn.eps

        responses = {key: self._first_order_response(mo_basis_bundle, key, orbitals) for key in (key_x, key_y)}
        response_x, response_y = responses[key_x], responses[key_y]

        # J_pqij couples the responses on different occupied orbitals: 4<pq|ij> - <pq|ji> - <pj|qi> for a real pair,
        # <pq|ji> - <pj|qi> for an imaginary one, where the bra-bra and ket-ket products change sign and the 4<pq|ij>
        # cancels. Contracting it with each response of y once makes every element below a single product.
        coulomb = mo_basis_bundle.ERI[:, :, o, o]                                       # <pq|ij>
        exchange_ji = coulomb.swapaxes(2, 3)                                            # <pq|ji>
        exchange_qi = mo_basis_bundle.ERI[:, o, :, o].swapaxes(1, 2).swapaxes(2, 3)     # <pj|qi>
        J = exchange_ji - exchange_qi if imaginary_x else 4 * coulomb - exchange_ji - exchange_qi
        coupled_y = [oe.contract('kl,ikjl->ij', U[:, o], J) for U in response_y.U]

        # For a symmetric pair only the upper triangle is computed, then mirrored.
        symmetric = key_x == key_y
        d2E = np.zeros((len(response_x.U), len(response_y.U)))
        for group_x, atom_x in enumerate(response_x.atoms):
            for group_y, atom_y in enumerate(response_y.atoms):
                if symmetric and group_y < group_x:
                    continue
                skeleton = self._skeleton_second_derivatives(mo_basis_bundle, key_x, atom_x, key_y, atom_y)
                for a in range(3):
                    for b in range(3):
                        x, y = 3 * group_x + a, 3 * group_y + b
                        if symmetric and y < x:
                            continue
                        d2E[x, y] = self._second_derivative_element(
                            o, eps, response_x.U[x], response_y.U[y], response_x.F[x], response_y.F[y],
                            response_x.S[x], response_y.S[y], coupled_y[y], skeleton.h[a, b],
                            None if skeleton.S is None else skeleton.S[a, b],
                            None if skeleton.ERI is None else skeleton.ERI[a, b])

        if symmetric:
            d2E = d2E + np.triu(d2E, 1).T
        d2E += self._nuclear_second_derivative(key_x, key_y)
        return derivative.sign * d2E

    @staticmethod
    def _second_derivative_element(o, eps, U_x, U_y, F_x, F_y, S_x, S_y, coupled_y, h_xy, S_xy=None, ERI_xy=None):
        """One element of the second derivative, electronic part, for two real or two imaginary perturbations.

        Parameters
        ----------
        o : slice
            The occupied orbitals.
        eps : ndarray, shape (nbf,)
            Orbital energies.
        U_x, U_y : ndarray, shape (nbf, nbf)
            Orbital responses U[p, q] (imaginary parts for an imaginary pair).
        F_x, F_y, S_x, S_y : ndarray, shape (nbf, nbf)
            Skeleton Fock and overlap derivatives (imaginary parts for an imaginary pair; S zero for a
            basis-independent perturbation).
        coupled_y : ndarray, shape (nbf, no)
            sum_qj J_pqij U_y[q, j], with the coupling J of the pair.
        h_xy : ndarray, shape (no, no)
            Skeleton second derivative of the one-electron Hamiltonian, occupied block.
        S_xy : ndarray, shape (no, no), optional
            Skeleton second derivative of the overlap; None where the pair has none.
        ERI_xy : ndarray, shape (no, no, no, no), optional
            Skeleton second derivative of <ij|kl>; None where the pair has none.

        Returns
        -------
        float
            2 sum_i h_ii + sum_ij (2<ij|ij> - <ij|ji>) - 2 sum_i eps_i S_ii - 2 sum_i eps_i eta_ii
            + 4 sum_pi eps_p U_x U_y + 4 sum_pi (U_x F_y + U_y F_x) + 4 sum_pi U_x coupled_y.

        Notes
        -----
        eq:d2E_real and eq:d2E_imaginary of general_hessian_theory.tex, which share this form; only J differs. With
        U_ip = -U_pi - S_pi (real) or Im U_ip = Im U_pi + Im S_pi (imaginary), the occupied orbital-energy and overlap
        terms combine into eta_ii = 2 sum_p (U_x,ip U_y,ip - S_x,ip S_y,ip), the same expression in both cases. Only the
        diagonal enters, since the reference orbitals are canonical (orbital energies eps_i, not a matrix eps_ij).
        """
        # eta_ii = 2 sum_p (U^x_ip U^y_ip - S^x_ip S^y_ip), the diagonal the canonical reference needs.
        eta = 2 * (oe.contract('ip,ip->i', U_x[o, :], U_y[o, :]) - oe.contract('ip,ip->i', S_x[o, :], S_y[o, :]))

        # Skeleton second derivative of the energy.
        element = 2 * oe.contract('ii->', h_xy)
        if ERI_xy is not None:
            element += oe.contract('ijij->', 2 * ERI_xy - ERI_xy.swapaxes(2, 3))
        if S_xy is not None:
            element -= 2 * oe.contract('ii,i->', S_xy, eps[o])
        # Orbital response.
        element -= 2 * oe.contract('i,i->', eta, eps[o])
        element += 4 * oe.contract('pi,pi->', U_x[:, o], F_y[:, o])
        element += 4 * oe.contract('pi,pi->', U_y[:, o], F_x[:, o])
        element += 4 * oe.contract('pi,pi,p->', U_x[:, o], U_y[:, o], eps)
        element += 4 * oe.contract('pi,pi->', U_x[:, o], coupled_y)
        return element

    def _first_order_response(self, mo_basis_bundle, key, orbitals):
        """Skeleton derivatives and orbital response for every direction of one perturbation.

        Parameters
        ----------
        mo_basis_bundle : types.SimpleNamespace
            MO-basis quantities from _setup_mo_basis.
        key : str
            A key of perturbations.ORBITAL_RESPONSE.
        orbitals : {'non-canonical', 'canonical'}
            Choice of the dependent pairs.

        Returns
        -------
        types.SimpleNamespace
            ``atoms``, the atom of each group of three directions (None for a field); ``F`` and ``S``, the skeleton
            Fock and overlap derivatives, shape (n, nbf, nbf), S zero for a basis-independent perturbation; ``U``, the
            list of n orbital responses. For an imaginary perturbation F, S and U are the imaginary parts.

        Notes
        -----
        The magnetic field is measured from the gauge origin of hamiltonian.py (perturbations.compute_magnetic_gauge_origin),
        so the result matches a finite difference of the same Hamiltonian.
        """
        atoms = list(mo_basis_bundle.atoms) if key in PER_ATOM_PARAMETERS else [None]
        origin = compute_magnetic_gauge_origin(self.parameters) if key == 'F_mag' else None
        F, S = [], []
        for atom in atoms:
            skeleton = self._skeleton_derivatives(mo_basis_bundle, key, atom=atom, origin=origin)
            F.extend(skeleton.F)
            if skeleton.S is not None:
                S.extend(skeleton.S)
        F = np.array(F)
        kernel = self._build_cphf_kernel(mo_basis_bundle, ORBITAL_RESPONSE[key])
        if ORBITAL_RESPONSE[key].basis_dependent:
            S = np.array(S)
            U = self._solve_cphf(mo_basis_bundle, kernel, F, S, orbitals)
        else:
            S = np.zeros_like(F)
            U = self._solve_cphf(mo_basis_bundle, kernel, F, orbitals=orbitals)
        return SimpleNamespace(atoms=atoms, F=F, S=S, U=U)

    def _skeleton_second_derivatives(self, mo_basis_bundle, key_x, atom_x, key_y, atom_y):
        """Second derivatives of the integrals with the MO coefficients held fixed, occupied block only.

        Parameters
        ----------
        mo_basis_bundle : types.SimpleNamespace
            MO-basis quantities from _setup_mo_basis.
        key_x, key_y : str
            Keys of perturbations.ORBITAL_RESPONSE, both real or both imaginary.
        atom_x, atom_y : int or None
            The atom of each per-atom perturbation; None for a field.

        Returns
        -------
        types.SimpleNamespace
            ``h``, shape (3, 3, no, no), the one-electron Hamiltonian, indexed [x direction, y direction]; ``S``, same
            shape, and ``ERI``, <ij|kl> with shape (3, 3, no, no, no, no), or None where the pair has none.

        Notes
        -----
        Only the nuclear-nuclear pair has overlap and two-electron second derivatives. The nuclear-field pair is
        d2H/dR dF = -d mu/dR, and the field-field pair is zero, since the dipole operator does not depend on the field.
        The imaginary pairs computed here are zero as well: the coupling -i P.Gamma/M is linear in P (the Gamma^2 term
        is omitted), the nuclear momentum and the magnetic field enter through separate terms, and neither moves the
        basis (general_hessian_theory.tex, One-Electron Skeleton Derivatives). For GIAOs the magnetic field would add
        real overlap, one-electron and two-electron terms here.
        """
        o, no = mo_basis_bundle.o, mo_basis_bundle.no
        C_occupied = mo_basis_bundle.C[:, o]
        h = np.zeros((3, 3, no, no))
        S = ERI = None
        if key_x == 'geom' and key_y == 'geom':
            C_p4 = psi4.core.Matrix.from_array(C_occupied)
            T = mo_basis_bundle.mints.mo_oei_deriv2('KINETIC', atom_x, atom_y, C_p4, C_p4)
            V = mo_basis_bundle.mints.mo_oei_deriv2('POTENTIAL', atom_x, atom_y, C_p4, C_p4)
            overlap = mo_basis_bundle.mints.mo_oei_deriv2('OVERLAP', atom_x, atom_y, C_p4, C_p4)
            repulsion = mo_basis_bundle.mints.ao_tei_deriv2(atom_x, atom_y)
            S = np.zeros((3, 3, no, no))
            ERI = np.zeros((3, 3, no, no, no, no))
            for a in range(3):
                for b in range(3):
                    h[a, b] = T[3 * a + b].np + V[3 * a + b].np
                    S[a, b] = overlap[3 * a + b].np
                    # (ij|kl) -> <ik|jl>
                    ERI[a, b] = oe.contract('mnls,mi,nj,lk,sq->ijkq', repulsion[3 * a + b].np, C_occupied, C_occupied,
                                            C_occupied, C_occupied).swapaxes(1, 2)
        elif 'geom' in (key_x, key_y) and 'F_el' in (key_x, key_y):
            atom = atom_x if key_x == 'geom' else atom_y
            dipole_derivative = mo_basis_bundle.mints.ao_elec_dip_deriv1(atom)
            for a in range(3):
                for b in range(3):
                    nuclear, field = (a, b) if key_x == 'geom' else (b, a)
                    # Psi4 orders the nine matrices as 3 * (dipole direction) + (nuclear direction).
                    h[a, b] = -oe.contract('mi,mn,nj->ij', C_occupied, dipole_derivative[nuclear + 3 * field].np,
                                           C_occupied)
        return SimpleNamespace(h=h, S=S, ERI=ERI)

    def _nuclear_second_derivative(self, key_x, key_y):
        """Second derivative of the nuclear energy of hamiltonian.py at zero field and zero nuclear momentum.

        Parameters
        ----------
        key_x, key_y : str
            Keys of perturbations.ORBITAL_RESPONSE.

        Returns
        -------
        ndarray, shape (n_x, n_y)
            The nuclear repulsion Hessian for a nuclear pair; -Z_A delta_ab for a nuclear-field pair, from
            -mu^n.F = -sum_A Z_A R_A.F; delta_AB delta_ab / M_A for a momentum pair, from P^2/2M;
            -Z_A/(2 M_A) eps[a, b, g] (R_A - R_O)_g for a momentum-magnetic field pair, from -m^n.B with
            m^n = sum_A Z_A/(2 M_A) (R_A - R_O) x P_A (Duston et al., J. Chem. Theory Comput. 20, 7904 (2024), Eq. 49);
            zero for every other pair, each of whose terms needs a nonzero field or momentum.
        """
        molecule = self.H.molecule
        natom = molecule.natom()
        Z = np.array([molecule.Z(A) for A in range(natom)])
        size = {key: 3 * natom if key in PER_ATOM_PARAMETERS else 3 for key in (key_x, key_y)}
        pair = frozenset({key_x, key_y})
        if pair == {'geom'}:
            return molecule.nuclear_repulsion_energy_deriv2().np
        if pair == {'P_nuc'}:
            return np.diag(np.repeat(np.reciprocal(compute_nuclear_masses(molecule)), 3))
        if pair == {'geom', 'F_el'}:
            nuclear_field = -np.kron(Z.reshape(-1, 1), np.eye(3))
        elif pair == {'P_nuc', 'F_mag'}:
            M = compute_nuclear_masses(molecule)
            R = np.array(molecule.geometry().np) - compute_magnetic_gauge_origin(self.parameters)
            nuclear_field = -np.einsum('abg,l,lg->lab', LEVI_CIVITA, Z / (2 * M), R).reshape(3 * natom, 3)
        else:
            return np.zeros((size[key_x], size[key_y]))
        return nuclear_field if key_x in PER_ATOM_PARAMETERS else nuclear_field.T
