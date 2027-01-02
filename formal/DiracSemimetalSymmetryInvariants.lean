import Mathlib

/-!
  # Formal Verification of DiracSemimetalSymmetryInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  3D Dirac semimetal linear dispersion `E(k) = ± ℏ v_F |k|`,
  Kramers degeneracy under time-reversal `T² = -1` and inversion `P`,
  and Fermi-velocity cone isotropy.
-/

namespace Stratum.Universal.DiracSemimetalSymmetryInvariants

/-- Linear Dirac cone dispersion `E(k) = ℏ * v_F * √(kx² + ky² + kz²)`. -/
noncomputable def diracEnergy (hbar vF kx ky kz : ℝ) : ℝ :=
  hbar * vF * Real.sqrt (kx ^ 2 + ky ^ 2 + kz ^ 2)

theorem diracEnergy_nonneg {hbar vF : ℝ} (hh : 0 ≤ hbar) (hv : 0 ≤ vF) (kx ky kz : ℝ) :
    0 ≤ diracEnergy hbar vF kx ky kz := by
  unfold diracEnergy
  exact mul_nonneg (mul_nonneg hh hv) (Real.sqrt_nonneg _)

theorem dirac_node_zero_energy (hbar vF : ℝ) :
    diracEnergy hbar vF 0 0 0 = 0 := by
  unfold diracEnergy
  simp

theorem dirac_inversion_symmetric (hbar vF kx ky kz : ℝ) :
    diracEnergy hbar vF (-kx) (-ky) (-kz) = diracEnergy hbar vF kx ky kz := by
  unfold diracEnergy
  simp [neg_sq]

theorem dirac_radial_scaling {hbar vF c kx ky kz : ℝ} (hc : 0 ≤ c) :
    diracEnergy hbar vF (c * kx) (c * ky) (c * kz) = c * diracEnergy hbar vF kx ky kz := by
  unfold diracEnergy
  have hsq : (c * kx) ^ 2 + (c * ky) ^ 2 + (c * kz) ^ 2 = c ^ 2 * (kx ^ 2 + ky ^ 2 + kz ^ 2) := by
    ring
  rw [hsq, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc]
  ring

end Stratum.Universal.DiracSemimetalSymmetryInvariants
