"""Contains the analytic second derivatives of the RHF energy."""

from types import SimpleNamespace

import numpy as np
import opt_einsum as oe
import psi4
from apyib.analytic_base import AnalyticDerivative
from apyib.perturbations import EnergyDerivative, ORBITAL_RESPONSE

# Perturbations whose second derivatives are implemented. The imaginary ones (magnetic field, vector potential,
# nuclear momentum) wait on the real-arithmetic form with its sign changes (stage H).
SECOND_DERIVATIVE_PERTURBATIONS = ('geom', 'F_el')

# Parameters that must be zero: the derivatives are taken at zero field and zero nuclear momentum, where the skeleton
# second derivatives below are the full ones.
FIELD_PARAMETERS = ('F_el', 'F_mag', 'F_mom', 'P_nuc')


class EnergyHessian(AnalyticDerivative):
    """Analytic second derivative of the RHF energy with respect to two real perturbations.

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
    the nuclear repulsion for the Hessian, -mu^n.F for the APT.

    One formula serves every pair: it is symmetric in the two perturbations and holds whether or not either is basis
    dependent (a basis-independent one has no overlap derivatives). The energy of an RHF wavefunction does not depend
    on a frozen core, so neither does this result.
    """

    def compute_hessian(self, derivative, orbitals='non-canonical'):
        """Compute an analytic second derivative of the RHF energy.

        Parameters
        ----------
        derivative : perturbations.EnergyDerivative
            Two stepped parameters, each 'geom' or 'F_el', and the sign multiplying the energy derivative.
        orbitals : {'non-canonical', 'canonical'}, optional
            Choice of the dependent orbital response pairs (default 'non-canonical'). The result does not depend on it.

        Returns
        -------
        ndarray, shape (n_x, n_y)
            sign * d2E/dx dy, indexed like the finite-difference result: 3*natom Cartesian coordinates for 'geom', 3
            field directions for 'F_el'.

        Raises
        ------
        ValueError
            If the derivative is not a second derivative, a field or nuclear momentum is switched on, or orbitals is
            not recognized.
        NotImplementedError
            For a perturbation other than 'geom' and 'F_el'.
        """
        if not isinstance(derivative, EnergyDerivative) or len(derivative.stepped_parameters) != 2:
            raise ValueError("EnergyHessian computes second derivatives; pass an EnergyDerivative stepping two "
                             "parameters, e.g. perturbations.HESSIAN.")
        for key in derivative.stepped_parameters:
            if key not in SECOND_DERIVATIVE_PERTURBATIONS:
                raise NotImplementedError(f"{derivative.name}: analytic second derivatives are implemented for "
                                          f"{SECOND_DERIVATIVE_PERTURBATIONS}, not {key!r}.")
        for key in FIELD_PARAMETERS:
            if np.any(np.asarray(self.parameters.get(key, 0.0)) != 0):
                raise ValueError(f"{derivative.name}: the analytic second derivatives are taken at zero field and "
                                 f"zero nuclear momentum, but {key} is nonzero.")
        if orbitals not in ('non-canonical', 'canonical'):
            raise ValueError(f"orbitals must be 'non-canonical' or 'canonical', not {orbitals!r}.")

        key_x, key_y = derivative.stepped_parameters
        m = self._setup_mo_basis()
        o, eps = m.o, self.wfn.eps

        responses = {key: self._first_order_response(m, key, orbitals) for key in (key_x, key_y)}
        response_x, response_y = responses[key_x], responses[key_y]

        # J_pqij = 4<pq|ij> - <pq|ji> - <pi|qj>, which couples the two orbital responses; contracting it with each
        # response of y once makes every element below a single product.
        J = 4 * m.ERI[:, :, o, o] - m.ERI[:, :, o, o].swapaxes(2, 3) - m.ERI[:, o, :, o].swapaxes(1, 2).swapaxes(2, 3)
        coupled_y = [oe.contract('kl,ikjl->ij', U[:, o], J) for U in response_y.U]

        # For a symmetric pair only the upper triangle is computed, then mirrored.
        symmetric = key_x == key_y
        d2E = np.zeros((len(response_x.U), len(response_y.U)))
        for group_x, atom_x in enumerate(response_x.atoms):
            for group_y, atom_y in enumerate(response_y.atoms):
                if symmetric and group_y < group_x:
                    continue
                skeleton = self._skeleton_second_derivatives(m, key_x, atom_x, key_y, atom_y)
                for a in range(3):
                    for b in range(3):
                        x, y = 3 * group_x + a, 3 * group_y + b
                        if symmetric and y < x:
                            continue
                        U_x, U_y = response_x.U[x], response_y.U[y]
                        F_x, F_y = response_x.F[x], response_y.F[y]
                        S_x, S_y = response_x.S[x], response_y.S[y]

                        # Second-order change of the occupied overlap: symmetrized U products minus overlap products.
                        eta = (oe.contract('im,jm->ij', U_x[o, :], U_y[o, :])
                               + oe.contract('im,jm->ij', U_y[o, :], U_x[o, :])
                               - oe.contract('im,jm->ij', S_x[o, :], S_y[o, :])
                               - oe.contract('im,jm->ij', S_y[o, :], S_x[o, :]))

                        # Skeleton second derivative of the energy.
                        element = 2 * oe.contract('ii->', skeleton.h[a, b])
                        if skeleton.ERI is not None:
                            element += oe.contract('ijij->', 2 * skeleton.ERI[a, b] - skeleton.ERI[a, b].swapaxes(2, 3))
                        if skeleton.S is not None:
                            element -= 2 * oe.contract('ii,i->', skeleton.S[a, b], eps[o])
                        # Orbital response.
                        element -= 2 * oe.contract('ii,i->', eta, eps[o])
                        element += 4 * oe.contract('pi,pi->', U_x[:, o], F_y[:, o])
                        element += 4 * oe.contract('pi,pi->', U_y[:, o], F_x[:, o])
                        element += 4 * oe.contract('pi,pi,p->', U_x[:, o], U_y[:, o], eps)
                        element += 4 * oe.contract('pi,pi->', U_x[:, o], coupled_y[y])
                        d2E[x, y] = element

        if symmetric:
            d2E = d2E + np.triu(d2E, 1).T
        d2E += self._nuclear_second_derivative(key_x, key_y)
        return derivative.sign * d2E

    def _first_order_response(self, m, key, orbitals):
        """Skeleton derivatives and orbital response for every direction of one perturbation.

        Parameters
        ----------
        m : types.SimpleNamespace
            MO-basis quantities from _setup_mo_basis.
        key : str
            'geom' or 'F_el'.
        orbitals : {'non-canonical', 'canonical'}
            Choice of the dependent pairs.

        Returns
        -------
        types.SimpleNamespace
            ``atoms``, the atom of each group of three directions (None for a field); ``F`` and ``S``, the skeleton
            Fock and overlap derivatives, shape (n, nbf, nbf), S zero for a basis-independent perturbation; ``U``, the
            list of n orbital responses.
        """
        atoms = list(m.atoms) if key == 'geom' else [None]
        F, S = [], []
        for atom in atoms:
            skeleton = self._skeleton_derivatives(m, key, atom=atom)
            F.extend(skeleton.F)
            if skeleton.S is not None:
                S.extend(skeleton.S)
        F = np.array(F)
        kernel = self._build_cphf_kernel(m, ORBITAL_RESPONSE[key])
        if ORBITAL_RESPONSE[key].basis_dependent:
            S = np.array(S)
            U = self._solve_cphf(m, kernel, F, S, orbitals)
        else:
            S = np.zeros_like(F)
            U = self._solve_cphf(m, kernel, F, orbitals=orbitals)
        return SimpleNamespace(atoms=atoms, F=F, S=S, U=U)

    def _skeleton_second_derivatives(self, m, key_x, atom_x, key_y, atom_y):
        """Second derivatives of the integrals with the MO coefficients held fixed, occupied block only.

        Parameters
        ----------
        m : types.SimpleNamespace
            MO-basis quantities from _setup_mo_basis.
        key_x, key_y : str
            'geom' or 'F_el'.
        atom_x, atom_y : int or None
            The atom of each nuclear perturbation; None for a field.

        Returns
        -------
        types.SimpleNamespace
            ``h``, shape (3, 3, no, no), the one-electron Hamiltonian, indexed [x direction, y direction]; ``S``, same
            shape, and ``ERI``, <ij|kl> with shape (3, 3, no, no, no, no), or None where the pair has none.

        Notes
        -----
        Only the nuclear-nuclear pair has overlap and two-electron second derivatives. The nuclear-field pair is
        d2H/dR dF = -d mu/dR, and the field-field pair is zero, since the dipole operator does not depend on the field.
        """
        o, no = m.o, m.no
        C_occupied = m.C[:, o]
        h = np.zeros((3, 3, no, no))
        S = ERI = None
        if key_x == 'geom' and key_y == 'geom':
            C_p4 = psi4.core.Matrix.from_array(C_occupied)
            T = m.mints.mo_oei_deriv2('KINETIC', atom_x, atom_y, C_p4, C_p4)
            V = m.mints.mo_oei_deriv2('POTENTIAL', atom_x, atom_y, C_p4, C_p4)
            overlap = m.mints.mo_oei_deriv2('OVERLAP', atom_x, atom_y, C_p4, C_p4)
            repulsion = m.mints.ao_tei_deriv2(atom_x, atom_y)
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
            dipole_derivative = m.mints.ao_elec_dip_deriv1(atom)
            for a in range(3):
                for b in range(3):
                    nuclear, field = (a, b) if key_x == 'geom' else (b, a)
                    # Psi4 orders the nine matrices as 3 * (dipole direction) + (nuclear direction).
                    h[a, b] = -oe.contract('mi,mn,nj->ij', C_occupied, dipole_derivative[nuclear + 3 * field].np,
                                           C_occupied)
        return SimpleNamespace(h=h, S=S, ERI=ERI)

    def _nuclear_second_derivative(self, key_x, key_y):
        """Second derivative of the nuclear energy, the nuclear repulsion and -mu^n.F.

        Parameters
        ----------
        key_x, key_y : str
            'geom' or 'F_el'.

        Returns
        -------
        ndarray, shape (n_x, n_y)
            The nuclear repulsion Hessian for a nuclear pair; -Z_A delta_ab for a nuclear-field pair, from
            -mu^n.F = -sum_A Z_A R_A.F; zero for a field pair.
        """
        if key_x == 'geom' and key_y == 'geom':
            return self.H.molecule.nuclear_repulsion_energy_deriv2().np
        if key_x == 'F_el' and key_y == 'F_el':
            return np.zeros((3, 3))
        Z = np.array([self.H.molecule.Z(A) for A in range(self.H.molecule.natom())])
        nuclear_field = -np.kron(Z.reshape(-1, 1), np.eye(3))
        return nuclear_field if key_x == 'geom' else nuclear_field.T
