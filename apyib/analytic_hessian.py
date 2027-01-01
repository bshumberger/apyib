"""Contains the analytic second derivatives of the RHF energy."""

from types import SimpleNamespace

import numpy as np
import opt_einsum as oe
import psi4
from apyib.analytic_base import AnalyticDerivative
from apyib.integrals import compute_nuclear_masses
from apyib.perturbations import (EnergyDerivative, LEVI_CIVITA, ORBITAL_RESPONSE, PER_ATOM_PARAMETERS,
                                 compute_magnetic_gauge_origin)

# Pairs of imaginary perturbations whose skeleton second derivative h^{xy} comes from a term the Hamiltonian of
# hamiltonian.py leaves out, so an analytic value would describe a different Hamiltonian from the finite-difference
# one: the diamagnetic terms, quadratic in the magnetic field and the vector potential, and the coupling of Gamma to
# the vector potential, which is not derived.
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

    Two real perturbations (nuclear position, electric field) and two imaginary ones (nuclear momentum, magnetic field)
    share one formula, written in real arithmetic, with the imaginary parts of U, F and S for an imaginary pair. Only
    the orbital Hessian coupling the two responses differs: A' for a real pair and A'' for an imaginary pair, the CPHF
    orbital Hessians with the virtual index pair extended to all orbitals. The formula keeps the overlap and
    two-electron terms, so it holds whether or not either perturbation is basis dependent; GIAOs would enter through
    those terms, but Psi4 has no GIAO integrals, so they raise. For a real and an imaginary perturbation every
    electronic term pairs with its negative, so only the nuclear part remains. The energy of an RHF wavefunction does
    not depend on a frozen core, so neither does this result.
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
            # Real x imaginary: every electronic term pairs with its negative, whatever the basis dependence.
            #   d2E^{xy} = d2E_nuc^{xy}
            return derivative.sign * self._nuclear_second_derivative(key_x, key_y)

        mo_basis_bundle = self._setup_mo_basis()
        o, eps, ERI = mo_basis_bundle.o, self.wfn.eps, mo_basis_bundle.ERI  # ERI[p, q, r, s] = <pq|rs>

        # Skeleton derivatives F^x, S^x and CPHF responses U^x, solved once when both perturbations are the same.
        response_x = self._first_order_response(mo_basis_bundle, key_x, orbitals)
        response_y = response_x if key_y == key_x else self._first_order_response(mo_basis_bundle, key_y, orbitals)

        # Orbital Hessian coupling the two responses, the CPHF A' or A'' with a, b extended to all orbitals p, q:
        #   real:       A'_pqij  = 2<pq|ij> - <pq|ji> + 2<pj|iq> - <pj|qi>
        #   imaginary:  A''_pqij = 2<pj|iq> - <pj|qi> - 2<pq|ij> + <pq|ji>
        if imaginary_x:
            A = (2 * ERI[:, o, o, :].transpose(0, 3, 2, 1) - ERI[:, o, :, o].transpose(0, 2, 3, 1)
                 - 2 * ERI[:, :, o, o] + ERI[:, :, o, o].swapaxes(2, 3))
        else:
            A = (2 * ERI[:, :, o, o] - ERI[:, :, o, o].swapaxes(2, 3)
                 + 2 * ERI[:, o, o, :].transpose(0, 3, 2, 1) - ERI[:, o, :, o].transpose(0, 2, 3, 1))
        #   (A U^y)_pi = sum_qj A_pqij U^y_qj, once per direction y so each element below is a single product.
        A_U_y = [oe.contract('qj,pqij->pi', U[:, o], A) for U in response_y.U]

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
                            response_x.S[x], response_y.S[y], A_U_y[y], skeleton.h[a, b],
                            None if skeleton.S is None else skeleton.S[a, b],
                            None if skeleton.ERI is None else skeleton.ERI[a, b])

        if symmetric:
            d2E = d2E + np.triu(d2E, 1).T
        d2E += self._nuclear_second_derivative(key_x, key_y)
        return derivative.sign * d2E

    @staticmethod
    def _second_derivative_element(o, eps, U_x, U_y, F_x, F_y, S_x, S_y, A_U_y, h_xy, S_xy=None, ERI_xy=None):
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
        A_U_y : ndarray, shape (nbf, no)
            (A U^y)_pi = sum_qj A_pqij U^y_qj, with the orbital Hessian A' (real pair) or A'' (imaginary pair).
        h_xy : ndarray, shape (no, no)
            Skeleton second derivative of the one-electron Hamiltonian, occupied block.
        S_xy : ndarray, shape (no, no), optional
            Skeleton second derivative of the overlap; None where the pair has none.
        ERI_xy : ndarray, shape (no, no, no, no), optional
            Skeleton second derivative of <ij|kl>; None where the pair has none.

        Returns
        -------
        float
            The electronic d2E^{xy}.

        Notes
        -----
        The real and imaginary pairs share this form; only A differs. With U_ip = -U_pi - S_pi (real) or
        Im U_ip = Im U_pi + Im S_pi (imaginary), the occupied orbital-energy and overlap terms combine into the same
        eta_ii in both cases. Only its diagonal enters, since the reference orbitals are canonical (orbital energies
        eps_i, not a matrix eps_ij).
        """
        #   eta_ii = 2 sum_p (U^x_ip U^y_ip - S^x_ip S^y_ip)
        eta = 2 * (oe.contract('ip,ip->i', U_x[o, :], U_y[o, :]) - oe.contract('ip,ip->i', S_x[o, :], S_y[o, :]))

        #   d2E^{xy} = 2 sum_i h^{xy}_ii + sum_ij (2<ij|ij>^{xy} - <ij|ji>^{xy}) - 2 sum_i eps_i S^{xy}_ii
        #            - 2 sum_i eps_i eta_ii
        #            + 4 sum_pi eps_p U^x_pi U^y_pi + 4 sum_pi U^x_pi F^y_pi + 4 sum_pi U^y_pi F^x_pi
        #            + 4 sum_pi U^x_pi (A U^y)_pi
        return (2 * oe.contract('ii->', h_xy)
                + (0.0 if ERI_xy is None else oe.contract('ijij->', 2 * ERI_xy - ERI_xy.swapaxes(2, 3)))
                - (0.0 if S_xy is None else 2 * oe.contract('ii,i->', S_xy, eps[o]))
                - 2 * oe.contract('i,i->', eta, eps[o])
                + 4 * oe.contract('pi,pi,p->', U_x[:, o], U_y[:, o], eps)
                + 4 * oe.contract('pi,pi->', U_x[:, o], F_y[:, o])
                + 4 * oe.contract('pi,pi->', U_y[:, o], F_x[:, o])
                + 4 * oe.contract('pi,pi->', U_x[:, o], A_U_y))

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
        The magnetic field is measured from the gauge origin of hamiltonian.py
        (perturbations.compute_magnetic_gauge_origin), so the result matches a finite difference of the same
        Hamiltonian.
        """
        response = ORBITAL_RESPONSE[key]
        atoms = list(mo_basis_bundle.atoms) if key in PER_ATOM_PARAMETERS else [None]
        origin = compute_magnetic_gauge_origin(self.parameters) if key == 'F_mag' else None
        skeletons = [self._skeleton_derivatives(mo_basis_bundle, key, atom=atom, origin=origin) for atom in atoms]
        F = np.concatenate([skeleton.F for skeleton in skeletons])
        S = np.concatenate([skeleton.S for skeleton in skeletons]) if response.basis_dependent else np.zeros_like(F)

        #   sum_bj G_aibj U^x_bj = B^x_ai,  with B^x built from F^x (and S^x when the basis depends on x)
        orbital_hessian = self._build_orbital_hessian(mo_basis_bundle, response)
        U = self._solve_cphf(mo_basis_bundle, orbital_hessian, F, S if response.basis_dependent else None, orbitals)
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
        basis. For GIAOs the magnetic field would add real overlap, one-electron and two-electron terms here.
        """
        o, no, mints = mo_basis_bundle.o, mo_basis_bundle.no, mo_basis_bundle.mints
        C_occupied = mo_basis_bundle.C[:, o]
        h = np.zeros((3, 3, no, no))
        S = ERI = None
        if key_x == 'geom' and key_y == 'geom':
            #   h^{RR'}_ij = T^{RR'}_ij + V^{RR'}_ij,   S^{RR'}_ij,
            #   <ij|kl>^{RR'} = sum C_mu,i C_nu,j C_lambda,k C_sigma,l <mu nu|lambda sigma>^{RR'}
            C_p4 = psi4.core.Matrix.from_array(C_occupied)
            T = mints.mo_oei_deriv2('KINETIC', atom_x, atom_y, C_p4, C_p4)
            V = mints.mo_oei_deriv2('POTENTIAL', atom_x, atom_y, C_p4, C_p4)
            overlap = mints.mo_oei_deriv2('OVERLAP', atom_x, atom_y, C_p4, C_p4)
            repulsion = mints.ao_tei_deriv2(atom_x, atom_y)  # chemist (mu nu|lambda sigma)
            S = np.zeros((3, 3, no, no))
            ERI = np.zeros((3, 3, no, no, no, no))
            for a in range(3):
                for b in range(3):
                    h[a, b] = T[3 * a + b].np + V[3 * a + b].np
                    S[a, b] = overlap[3 * a + b].np
                    # (ij|kl) in the MO basis, then reordered to <ik|jl>.
                    ERI[a, b] = oe.contract('mnls,mi,nj,lk,sq->ijkq', repulsion[3 * a + b].np, C_occupied, C_occupied,
                                            C_occupied, C_occupied).swapaxes(1, 2)
        elif 'geom' in (key_x, key_y) and 'F_el' in (key_x, key_y):
            #   h^{RF}_ij = -sum C_mu,i C_nu,j (d mu_F / dR)_mu,nu
            atom = atom_x if key_x == 'geom' else atom_y
            dipole_derivative = mints.ao_elec_dip_deriv1(atom)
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
            Rows and columns in the order of key_x and key_y; zero for every pair not listed in the comments below,
            each of whose terms needs a nonzero field or momentum.

        Notes
        -----
        The momentum-magnetic field term comes from -m^n.B with m^n = sum_A Z_A/(2 M_A) (R_A - R_O) x P_A
        (Duston et al., J. Chem. Theory Comput. 20, 7904 (2024), Eq. 49).
        """
        molecule = self.H.molecule
        natom = molecule.natom()
        Z = np.array([molecule.Z(A) for A in range(natom)])
        pair = frozenset({key_x, key_y})
        if pair == {'geom'}:
            #   d2E_nuc / dR_Aa dR_Bb = d2/dR_Aa dR_Bb sum_{C<D} Z_C Z_D / |R_C - R_D|
            return molecule.nuclear_repulsion_energy_deriv2().np
        if pair == {'P_nuc'}:
            #   d2E_nuc / dP_Aa dP_Bb = delta_AB delta_ab / M_A,   from sum_A P_A^2 / 2M_A
            return np.diag(np.repeat(np.reciprocal(compute_nuclear_masses(molecule)), 3))
        if pair == {'geom', 'F_el'}:
            #   d2E_nuc / dR_Aa dF_b = -Z_A delta_ab,   from -mu^n.F = -sum_A Z_A R_A.F
            per_atom_by_field = -np.kron(Z.reshape(-1, 1), np.eye(3))
        elif pair == {'P_nuc', 'F_mag'}:
            #   d2E_nuc / dP_Aa dB_b = -Z_A/(2 M_A) sum_g eps_abg (R_A - R_O)_g,   from -m^n.B
            M = compute_nuclear_masses(molecule)
            R = np.array(molecule.geometry().np) - compute_magnetic_gauge_origin(self.parameters)
            per_atom_by_field = -np.einsum('abg,A,Ag->Aab', LEVI_CIVITA, Z / (2 * M), R).reshape(3 * natom, 3)
        else:
            size = {key: 3 * natom if key in PER_ATOM_PARAMETERS else 3 for key in (key_x, key_y)}
            return np.zeros((size[key_x], size[key_y]))
        return per_atom_by_field if key_x in PER_ATOM_PARAMETERS else per_atom_by_field.T
