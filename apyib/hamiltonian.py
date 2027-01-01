"""Contains the Hamiltonian object."""

import psi4
import numpy as np
import opt_einsum as oe
from apyib.integrals import compute_nuclear_masses, compute_phase_space_coupling
from apyib.perturbations import LEVI_CIVITA, compute_magnetic_gauge_origin, get_field

class Hamiltonian(object):
    """
    Atomic orbital Hamiltonian object.
    """
    # Define the specific properties of the Hamiltonian which is dependent on the molecule.
    def __init__(self, parameters):
        """Build AO integrals for the given molecular geometry and basis set.

        Parameters
        ----------
        parameters : dict
            Calculation parameters.  Required keys: ``'geom'``, ``'basis'``,
            ``'freeze_core'``.  Optional keys: ``'isotopes'``,
            ``'magnetic_gauge_origin'``, ``'gauge_origin'``, the fields ``'F_el'``,
            ``'F_mag'``, ``'F_mom'`` (three components each; left out or None is no
            field), and ``'P_nuc'`` (nuclear momentum, natom x 3; a nonzero value
            needs the grid and locality keys of integrals.compute_phase_space_coupling).

        Attributes
        ----------
        molecule : psi4.core.Molecule
        basis_set : psi4.core.BasisSet
        T, V, S, ERI : ndarray
            AO kinetic, potential, overlap, and electron-repulsion integrals.
        E_nuc : float
            Nuclear potential energy: the nuclear repulsion, the nuclear dipole in the electric field (-mu^n . F,
            from Psi4), and, when both P_nuc and F_mag are set, the nuclear magnetic moment in the magnetic field
            (-m^n . B).
        mu_el : list of ndarray
            AO electric-dipole integrals (only when an electric field is set).
        mu_mag : list of complex ndarray
            AO magnetic-dipole integrals (only when a magnetic field is set).
        phase_space_coupling : PhaseSpaceCoupling or None
            Gamma and related integrals (only when P_nuc is nonzero).
        T_nuc : float
            Nuclear kinetic energy P^2/2M (only when P_nuc is given).
        """
        # Clear previous options incase of serial calculations.
        psi4.core.clean_options()

        # Set the basis set for the calculation.
        psi4.set_options({'basis': parameters['basis']})

        # Apply frozen core approximation.
        psi4.set_options({'freeze_core': parameters['freeze_core']})

        # Define the molecule and basis set as properties of the Hamiltonian.
        self.molecule = psi4.geometry(parameters['geom'])
        # Apply isotopic substitutions if specified.
        if parameters.get('isotopes', None) is not None:
            for atom_idx, mass in parameters['isotopes'].items():
                self.molecule.set_mass(atom_idx, mass)
        self.basis_set = psi4.core.BasisSet.build(self.molecule)

        # Use the MintsHelper to get the AO integrals.
        mints = psi4.core.MintsHelper(self.basis_set)

        # Compute AO integrals.
        self.T = mints.ao_kinetic().np       # T_{\mu\nu} = \int \phi_{\mu}^*(r) \left( -\frac{1}{2} \nabla^2_r \right) \phi_{\nu}(r) dr
        self.V = mints.ao_potential().np     # V_{\mu\nu} = \int \phi_{\mu}^*(r) \left( -\sum_A^N \frac{Z}{r_A} \right) \phi_{\nu}(r) dr
        self.ERI = mints.ao_eri().np         # (\mu \nu|\lambda \sigma) = \int \phi_{\mu}^*(r_1) \phi_{\nu}(r_1) r_{12}^{-1} \phi_{\lambda}^*(r_2) \phi_{\sigma}(r_2) dr_1 dr_2
        self.S = mints.ao_overlap().np       # S_{\mu\nu} = \int \phi_{\mu}^*(r) \phi_{\nu}(r) dr

        # ======================== Electric and Magnetic Fields ========================
        # Checked whether or not a field is on, so a gauge origin that would be ignored is caught where it is given.
        compute_magnetic_gauge_origin(parameters)

        # The fields, each zero when it is not given; only a nonzero field adds its terms.
        electric_field = get_field(parameters, 'F_el')
        magnetic_field = get_field(parameters, 'F_mag')
        vector_potential = get_field(parameters, 'F_mom')
        E_field = bool(np.any(electric_field))
        M_field = bool(np.any(magnetic_field))

        # Electric dipole AO integrals.
        if E_field == True:
            self.mu_el = mints.ao_dipole()       # \mu^{el}_{\mu\nu, \alpha} = -e \int \phi_{\mu}^*(r) r_{\alpha} \phi_{\nu}(r) dr
            for alpha in range(3):
                self.mu_el[alpha] = self.mu_el[alpha].np

        # Magnetic dipole AO integrals.
        if M_field == True:
            if parameters.get('magnetic_gauge_origin', None) == None or parameters.get('magnetic_gauge_origin', None) == 'common-origin' or  parameters.get('magnetic_gauge_origin', None) == 'distributed-origin':
                self.mu_mag = mints.ao_angular_momentum()    # \mu^{mag}_{\mu\nu, \alpha} = - \frac(e}{2 m_e} \int \phi_{\mu}^*(r) (r x p)_{\alpha} \phi_{\nu}(r) dr
                for alpha in range(3):
                    self.mu_mag[alpha] = -0.5j * self.mu_mag[alpha].np

            if parameters.get('magnetic_gauge_origin', None) == 'distributed-origin' and parameters.get('gauge_origin', None) != None:
                # Set up the Levi-Civita tensor.
                eps = np.array([[[0, 0, 0], 
                                 [0, 0, 1], 
                                 [0, -1, 0]],
                                [[0, 0, -1],
                                 [0, 0, 0,],
                                 [1, 0, 0]],
                                [[0, 1, 0], 
                                 [-1, 0, 0], 
                                 [0, 0, 0]]])

                self.nabla = mints.ao_nabla()
                R_O = parameters['gauge_origin']
                for alpha in range(3):
                    self.nabla[alpha] = self.nabla[alpha].np
                for beta in range(3):
                    for gamma in range(3):
                        for delta in range(3):
                            self.mu_mag[beta] += -0.5j * eps[beta, gamma, delta] * R_O[gamma] * self.nabla[delta]

        # Compute the nuclear repulsion energy, with -mu^n . F (Psi4 takes the field with the opposite sign).
        self.E_nuc = self.molecule.nuclear_repulsion_energy(list(-electric_field))

        # Add electric and magnetic potentials to the core Hamiltonian.
        for alpha in range(3):
            if E_field == True:
                self.V =  self.V - electric_field[alpha] * self.mu_el[alpha]
            if M_field == True:
                self.V =  self.V - magnetic_field[alpha] * self.mu_mag[alpha]

        # Vector potential (momentum) perturbation for VG APT finite-difference.
        if np.any(vector_potential):
            nabla_ao = mints.ao_nabla()
            for alpha in range(3):
                self.V = self.V - 1j * vector_potential[alpha] * nabla_ao[alpha].np

        # ======================== Nuclear Momentum (Phase Space) ========================
        # The phase-space Hamiltonian is sum_A (P_A - i Gamma_A)^2 / 2M_A + H_el (Tao et al., J. Chem. Phys. 162, 144111
        # (2025), Eq. 9). The Gamma^2 term is left out, as it is for the basis-free Gamma in Tao et al., J. Chem. Phys.
        # 161, 204107 (2024), p. 4. What remains is the nuclear kinetic energy P^2/2M and the coupling -i P.Gamma/M, which
        # vanishes at P = 0, so the nuclear momentum enters like the fields above.
        self.phase_space_coupling = None
        if parameters.get('P_nuc') is not None:
            P_nuc = np.array(parameters['P_nuc'])
            M = compute_nuclear_masses(self.molecule)
            if np.any(P_nuc):
                self.phase_space_coupling = compute_phase_space_coupling(parameters, self.molecule, self.basis_set,
                                                                         self.S)
                self.V = self.V - 1.0j * oe.contract('ab,abmn,a->mn', P_nuc, self.phase_space_coupling.Gamma,
                                                     np.reciprocal(M))
            self.T_nuc = oe.contract('ab,a->', P_nuc**2, np.reciprocal(2.0 * M))

            # The moving nuclei carry a magnetic moment m^n = sum_A Z_A/(2 M_A) (R_A - R_O) x P_A (Duston et al., J. Chem.
            # Theory Comput. 20, 7904 (2024), Eq. 49), the nuclear partner of the electronic -(1/2) L in mu_mag above,
            # and measured from the same gauge origin R_O. In the field it adds -m^n . B to the nuclear energy, as
            # -mu^n . F is added through nuclear_repulsion_energy. The term is bilinear in P and B, so it vanishes when
            # either is zero; its mixed derivative is Duston's nuclear term Z_A/(2 M_A) eps R_A (Eq. 58).
            if M_field:
                R = np.array(self.molecule.geometry().np) - compute_magnetic_gauge_origin(parameters)
                Z = np.array([self.molecule.Z(A) for A in range(self.molecule.natom())])
                nuclear_magnetic_moment = oe.contract('bgd,a,ag,ad->b', LEVI_CIVITA, Z / (2.0 * M), R, P_nuc)
                self.E_nuc -= nuclear_magnetic_moment @ magnetic_field
