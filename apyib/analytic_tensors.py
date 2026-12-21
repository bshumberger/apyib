"""Contains the analytic atomic tensors built from nuclear displacements paired with a field (AATs, VG APTs)."""

import numpy as np
import opt_einsum as oe
from apyib.analytic_base import AnalyticDerivative
from apyib.perturbations import ORBITAL_RESPONSE

GAUGES = ('common-origin', 'distributed-origin')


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
    wavefunctions. Only RHF is available so far; the correlated methods remain in analytic_aats and analytic_apts.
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
            Wavefunction normalization convention (default 'full'). RHF is normalized either way.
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
        if method != 'RHF':
            raise NotImplementedError(f"AnalyticTensor supports RHF only; for {method} use analytic_aats or "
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

        # Nuclear response, one atom at a time; with it the half-derivative overlap <p|d q/dR>.
        kernel_R = self._build_cphf_kernel(m, ORBITAL_RESPONSE['geom'])
        U_R, half_S = [], []
        for atom in m.atoms:
            skeleton_R = self._skeleton_derivatives(m, 'geom', atom=atom)
            U_R.extend(self._solve_cphf(m, kernel_R, skeleton_R.F, skeleton_R.S, orbitals))
            half_S.extend(skeleton_R.half_S)

        # Field response U_F[row atom][beta]: one solve at the common origin, or one per atom at that atom.
        kernel_F = self._build_cphf_kernel(m, ORBITAL_RESPONSE[field_key])
        if gauge == 'common-origin':
            U_F = [self._solve_cphf(m, kernel_F, self._skeleton_derivatives(m, field_key).F, orbitals=orbitals)]
            U_F = U_F * m.natom
        else:
            U_F = [self._solve_cphf(m, kernel_F, self._skeleton_derivatives(m, field_key, origin=geom[atom]).F,
                                    orbitals=orbitals)
                   for atom in m.atoms]

        # Im <dPsi/dR|dPsi/dF> for a determinant: 2 sum_em u^F_em (U^R_em + <m|d e/dR>), the 2 from the two spins.
        o, v_ = m.o, m.v_
        electronic = np.zeros((3 * m.natom, 3))
        for lambda_alpha in range(3 * m.natom):
            for beta in range(3):
                electronic[lambda_alpha, beta] = 2 * oe.contract('em,em', U_F[lambda_alpha // 3][beta][v_, o],
                                                                 U_R[lambda_alpha][v_, o] + half_S[lambda_alpha][o, v_].T)
        electronic *= self.perturbation.overlap_prefactor

        if gauge == 'common-origin':
            nuclear = self.perturbation.compute_nuclear_term(geom, Z)
        else:
            nuclear = np.zeros((3 * m.natom, 3))
        return electronic, nuclear
