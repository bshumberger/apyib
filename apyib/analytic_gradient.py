"""Contains the analytic first derivatives of the RHF energy."""

import numpy as np
from apyib.analytic_base import AnalyticDerivative
from apyib.perturbations import EnergyDerivative, ORBITAL_RESPONSE, PER_ATOM_PARAMETERS


class EnergyGradient(AnalyticDerivative):
    """Analytic first derivative of the RHF energy with respect to one perturbation.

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
    The analytic counterpart of fin_diff.compute_energy_derivative for a first derivative: both take an
    EnergyDerivative from perturbations.py, which names the perturbation and the sign. NUCLEAR_GRADIENT gives dE/dR;
    DIPOLE_MOMENT gives -dE/dF, the dipole moment. The result is the derivative of the total energy, so it includes
    the nuclear part: the nuclear repulsion for the gradient, -mu^n.F for the dipole moment.

    The SCF energy is stationary in the orbitals, so no orbital response is solved: only the integral derivatives
    enter. For an imaginary perturbation (magnetic field, vector potential, nuclear momentum) the occupied diagonal of
    every integral derivative vanishes, so only the nuclear part remains, which is zero at zero field and zero
    momentum. The energy of an RHF wavefunction does not depend on a frozen core, so neither does this result.
    """

    def compute_gradient(self, derivative):
        """Compute an analytic first derivative of the RHF energy.

        Parameters
        ----------
        derivative : perturbations.EnergyDerivative
            One stepped parameter and the sign multiplying the energy derivative.

        Returns
        -------
        ndarray, shape (n,)
            sign * dE/dx, indexed like the finite-difference result: 3*natom components for 'geom' and 'P_nuc', 3
            field directions for 'F_el', 'F_mag' and 'F_mom'.

        Raises
        ------
        ValueError
            If the derivative is not a first derivative, or a field or nuclear momentum is switched on.
        NotImplementedError
            For GIAOs (parameters['magnetic_gauge_origin'] == 'GIAO').
        """
        if not isinstance(derivative, EnergyDerivative) or len(derivative.stepped_parameters) != 1:
            raise ValueError("EnergyGradient computes first derivatives; pass an EnergyDerivative stepping one "
                             "parameter, e.g. perturbations.NUCLEAR_GRADIENT.")
        key, = derivative.stepped_parameters
        self._check_no_giao(derivative)
        self._check_zero_field_and_momentum(derivative)

        if ORBITAL_RESPONSE[key].imaginary:
            #   dE^x = dE_nuc^x
            return derivative.sign * self._nuclear_first_derivative(key)

        mo_basis_bundle = self._setup_mo_basis()
        o, eps = mo_basis_bundle.o, self.wfn.eps
        atoms = list(mo_basis_bundle.atoms) if key in PER_ATOM_PARAMETERS else [None]
        dE = []
        for atom in atoms:
            skeleton = self._skeleton_derivatives(mo_basis_bundle, key, atom=atom)
            # A basis-independent perturbation (the electric field) moves only the one-electron operator, so its
            # skeleton Fock derivative is h^x.
            h = skeleton.F if skeleton.h is None else skeleton.h
            for a in range(3):
                #   dE^x = 2 sum_i h^x_ii + sum_ij (2<ij|ij>^x - <ij|ji>^x) - 2 sum_i eps_i S^x_ii
                dE.append(self._skeleton_energy_derivative(
                    o, eps, h[a][o, o],
                    None if skeleton.S is None else skeleton.S[a][o, o],
                    None if skeleton.ERI is None else skeleton.ERI[a][o, o, o, o]))
        return derivative.sign * (np.array(dE) + self._nuclear_first_derivative(key))

    def _nuclear_first_derivative(self, key):
        """First derivative of the nuclear energy of hamiltonian.py at zero field and zero nuclear momentum.

        Parameters
        ----------
        key : str
            A key of perturbations.ORBITAL_RESPONSE.

        Returns
        -------
        ndarray, shape (n,)
            3*natom components for a per-atom perturbation, 3 directions for a field; zero for the magnetic field
            (-m^n.B, m^n proportional to P), the vector potential (no nuclear term) and the nuclear momentum
            (P^2/2M), each of which needs a nonzero momentum.
        """
        molecule = self.H.molecule
        natom = molecule.natom()
        if key == 'geom':
            #   dE_nuc / dR_Aa = d/dR_Aa sum_{B<C} Z_B Z_C / |R_B - R_C|
            return molecule.nuclear_repulsion_energy_deriv1().np.ravel()
        if key == 'F_el':
            #   dE_nuc / dF_a = -sum_A Z_A R_A,a,   from -mu^n.F = -sum_A Z_A R_A.F
            Z = np.array([molecule.Z(A) for A in range(natom)])
            return -Z @ np.array(molecule.geometry().np)
        return np.zeros(3 * natom if key in PER_ATOM_PARAMETERS else 3)
