"""Contains the archived atomic-orbital formulation of the phase-space Hamiltonian (untested; kept for reference)."""

# Removed from apyib/hamiltonian.py on 2026-12-18, when the phase-space coupling became a nuclear-momentum perturbation
# that always uses the basis-free Gamma (apyib/integrals.py, compute_phase_space_coupling). This is the former
# "ps_formulation == 'atomic-orbital'" branch of Hamiltonian.__init__, unchanged apart from indentation; it ran inside
# the Hamiltonian with self (molecule, basis_set, S, V), parameters, mints, natom, and nbf in scope, and adds the
# Gamma^2 (zeta tilde) term to V. It was not known to work when archived.
#
# Equations: T. Duston et al., J. Chem. Theory Comput. 20, 7904 (2024), DOI 10.1021/acs.jctc.4c00662, and
# Z. Tao et al., J. Chem. Phys. 160, 124101 (2024), DOI 10.1063/5.0192083.

import numpy as np
import psi4
import opt_einsum as oe


def build_atomic_orbital_phase_space_terms(self, parameters, mints, natom, nbf):
    # Setting up the phase-space locality and partitioning parameters and partitioning prefactor.
    if parameters.get('ps_ao_locality_factor(w)', None) == None:
        w = 0.3
        print("Using default locality parameter, i.e. w = 0.3.")
    else:
        w = parameters.get('ps_ao_locality_factor(w)')

    # Building Gamma' (G1).
    # Compute (delta_BA + delta_CA) component.
    d = np.zeros((natom,nbf,nbf))
    for A in range(natom):
        for mu in range(nbf):
            for nu in range(nbf):
                if self.basis_set.function_to_center(mu) == A:
                    d[A][mu][nu] += 1
                if self.basis_set.function_to_center(nu) == A:
                    d[A][mu][nu] += 1

    # Compute linear momentum integrals.
    # Confirmed that nabla is the bare derivative integral without signs required for linear momentum integral, p. Confirmed
    # by analytic APT code which aligns with sign in CPHF notes for magnetic fields.
    self.nabla = mints.ao_nabla()   # p_{\mu\nu} = \int \phi_{\mu}^*(r) \frac{\partial}{\partial r} \phi_{\nu}(r) dr
    self.nabla = np.array(self.nabla)

    # Compute the electron translation factor (ETF) Gamma'.
    self.G1 = -0.5 * oe.contract('bmn,amn->abmn', self.nabla, d)

    # TEST: Test the sum of G1 is equal to the negative of the electronic momentum, eq.19.
    assert np.allclose(oe.contract('abmn->bmn', self.G1) + self.nabla, 0, atol=1e-12)

    # Building Gamma'' (G2).
    _me = psi4.qcel.constants.get("electron mass") # kg
    _na = psi4.qcel.constants.get("Avogadro constant") # 1/mol
    _u = 1/(1000 * _na) # kg

    X, M, elem, Z, uniq = self.molecule.to_arrays()
    X = np.array(X)
    M = np.array(M / (_me / _u)) # Converting to electron mass.
    self.M = M

    # Compute the locality factor, zeta.
    zeta = np.zeros((natom,nbf,nbf))
    for A in range(natom):
        for mu in range(nbf):
            B = self.basis_set.function_to_center(mu)
            for nu in range(nbf):
                C = self.basis_set.function_to_center(nu)
                if A == B and A == C:
                    zeta[A][mu][nu] += 1 # Chosen due to behavior of the function as it goes to zero, i.e. e^0 = 1.
                else:
                    zeta[A][mu][nu] += np.exp(-w * (2 * np.linalg.norm(X[A] - X[B])**2 * np.linalg.norm(X[A] - X[C])**2)/(np.linalg.norm(X[A] - X[B])**2 + np.linalg.norm(X[A] - X[C])**2))

    # Compute the recentering component, X_0.
    X_0 = np.zeros((3,nbf,nbf))
    sum_zeta = oe.contract('amn->mn', zeta)
    X_0 = oe.contract('amn,ab->bmn', zeta, X) / sum_zeta

    # TEST: Test the recentering condition, eq. 44.
    assert np.allclose(oe.contract('amn,ab->bmn', zeta, X) - oe.contract('amn,bmn->bmn', zeta, X_0), 0, atol=1e-12)

    # Compute recentered position, X_rcntr.
    X_rcntr = np.zeros((natom,3,nbf,nbf))
    for A in range(natom):
        for alpha in range(3):
            X_rcntr[A][alpha] += X[A][alpha] - X_0[alpha]

    # Compute the locality weighted massless momenta of intertia, K.
    K = np.zeros((3,3,nbf,nbf))
    K_int1 = - oe.contract('amn,abmn,abmn->mn', zeta, X_rcntr, X_rcntr)
    K_int2 = oe.contract('amn,abmn,acmn->bcmn', zeta, X_rcntr, X_rcntr)
    for alpha in range(3):
        K[alpha][alpha] += K_int1
    K += K_int2

    # Compute K inverse with indices ordered: mu, nu, alpha, beta.
    K_inv = np.swapaxes(np.swapaxes(K, 0, 2), 1, 3)
    for mu in range(nbf):
        for nu in range(nbf):
            #print(K_inv[mu][nu])
            K_inv[mu][nu] = np.linalg.inv(K_inv[mu][nu])
            #print(K_inv[mu][nu])

    # Compute the electronic momentum around atom A, l.
    # Confirmed angular momentum integrals do include negative sign associated with the linear momentum integral, p. Confirmed
    # by inclusion of the magnetic dipole operators in the Hamiltonian and consistent with definition of the magnetic dipole
    # operator in Stephens VCD derivation.
    l = np.zeros((natom,3,nbf,nbf))
    self.L = mints.ao_angular_momentum()
    self.L = np.array(self.L)
    for A in range(natom):
        l[A][0] += -self.L[0] - (X[A][1] * self.nabla[2] - X[A][2] * self.nabla[1])
        l[A][1] += -self.L[1] - (X[A][2] * self.nabla[0] - X[A][0] * self.nabla[2])
        l[A][2] += -self.L[2] - (X[A][0] * self.nabla[1] - X[A][1] * self.nabla[0])

    # Compute the atomic orbital centered angular momentum, J.
    J = np.zeros((3,nbf,nbf))
    for alpha in range(3):
        for mu in range(nbf):
            B = self.basis_set.function_to_center(mu)
            for nu in range(nbf):
                C = self.basis_set.function_to_center(nu)
                J[alpha][mu][nu] -= 0.5 * (l[B][alpha][mu][nu] + l[C][alpha][mu][nu])

    # Compute the electron rotation factor (ERF) Gamma''.
    K_inv_J = np.zeros((nbf,nbf, 3))
    J_swap = np.swapaxes(np.swapaxes(J, 0, 1), 1, 2)
    for mu in range(nbf):
        for nu in range(nbf):
            K_inv_J[mu][nu] += K_inv[mu][nu] @ J_swap[mu][nu]
    K_inv_J = np.swapaxes(np.swapaxes(K_inv_J, 1, 2), 0, 1)

    self.G2 = np.zeros((natom,3,nbf,nbf))
    for A in range(natom):
        for mu in range(nbf):
            for nu in range(nbf):
                self.G2[A][0][mu][nu] += zeta[A][mu][nu] * (X_rcntr[A][1][mu][nu] * K_inv_J[2][mu][nu] - X_rcntr[A][2][mu][nu] * K_inv_J[1][mu][nu])
                self.G2[A][1][mu][nu] += zeta[A][mu][nu] * (X_rcntr[A][2][mu][nu] * K_inv_J[0][mu][nu] - X_rcntr[A][0][mu][nu] * K_inv_J[2][mu][nu])
                self.G2[A][2][mu][nu] += zeta[A][mu][nu] * (X_rcntr[A][0][mu][nu] * K_inv_J[1][mu][nu] - X_rcntr[A][1][mu][nu] * K_inv_J[0][mu][nu])

    # TEST: Test the conservation of angular momentum, eq. 48.
    mom_con = oe.contract('abmn->bmn', self.G2)
    assert np.allclose(mom_con, 0, atol=1e-12)

    # TEST: Test relationship between Gamma'' and J, eq. 51.
    TEST = np.zeros((3,nbf,nbf))
    for A in range(natom):
        for mu in range(nbf):
            for nu in range(nbf):
                TEST[0][mu][nu] += X[A][1] * self.G2[A][2][mu][nu] - X[A][2] * self.G2[A][1][mu][nu]
                TEST[1][mu][nu] += X[A][2] * self.G2[A][0][mu][nu] - X[A][0] * self.G2[A][2][mu][nu]
                TEST[2][mu][nu] += X[A][0] * self.G2[A][1][mu][nu] - X[A][1] * self.G2[A][0][mu][nu]

    assert np.allclose(TEST - J, 0, atol=1e-12)

    # Compute total Gamma.
    self.G = self.G1 + self.G2

    # Building Gamma tilde.
    self.G_tilde = np.zeros((natom,3,nbf,nbf))

    # Compute the diagonalized overlap matrix, s.
    s, U = np.linalg.eigh(self.S)

    # Compute Gamma tilde.
    denom = np.zeros((nbf,nbf))
    for lambd in range(nbf):
        for sigma in range(nbf):
            denom[lambd][sigma] += (s[lambd] + s[sigma])
    self.G_tilde = 2.0 * oe.contract('ms,absl,ln->abmn', U, oe.contract('lm,abmn,ns->abls', U.T, self.G, U) / denom, U.T)

    # TEST: Testing Gamma tilde's relationship to Gamma with eq. 26.
    for A in range(natom):
        for alpha in range(3):
            GSSG = 0.5 * (self.G_tilde[A][alpha] @ self.S + self.S @ self.G_tilde[A][alpha])
            assert np.allclose(GSSG - self.G[A][alpha], 0, atol=1e-12)

    # Compute the second derivative coupling (SDC) integral, zeta tilde.
    self.zeta_tilde = - oe.contract('abml,ls,absn->abmn', self.G_tilde, self.S, self.G_tilde)

    # Adding zeta tilde to the potential operator.
    self.V = self.V + oe.contract('abmn,a->mn', self.zeta_tilde, np.reciprocal(2.0 * M))

    # Including nuclear momentum dependent terms in the Hamiltonian for finite-difference calculations.
    if parameters.get('P_nuc', None) != None:
        P_nuc = np.array(parameters['P_nuc'])
        # Adding first derivative coupling term.
        self.V = self.V - 1.0j * oe.contract('ab,abmn,a->mn', P_nuc, self.G, np.reciprocal(M))

        # Computing nuclear kinetic energy.
        self.T_nuc = oe.contract('ab,a->', P_nuc**2, np.reciprocal(2.0 * M))

    # The implemented equations for the phase-space Hamiltonian came from two
    # manuscripts: DOI: 10.1021/acs.jctc.4c00662 and DOI: 10.1063/5.0192083

