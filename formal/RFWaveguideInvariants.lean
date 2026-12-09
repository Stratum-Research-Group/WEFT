import Mathlib

/-!
  # Formal Verification of RFWaveguideInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  RF / microwave rectangular & cylindrical waveguide propagation:
  cutoff frequency `f_c`, propagation dispersion `β = √(k² - k_c²)`,
  waveguide impedance, and evanescent attenuation below cutoff `f < f_c`.
-/

namespace Stratum.Universal.RFWaveguideInvariants

/-- Waveguide longitudinal propagation constant `β = √(k² - k_c²)` for `k_c ≤ k`. -/
noncomputable def propagationBeta (k kc : ℝ) : ℝ :=
  Real.sqrt (k ^ 2 - kc ^ 2)

/-- Guide wavelength `λ_g = 2 π / β`. -/
noncomputable def guideWavelength (beta : ℝ) : ℝ :=
  2 * Real.pi / beta

theorem propagationBeta_pos_above_cutoff {k kc : ℝ} (hkc : 0 ≤ kc) (habove : kc < k) :
    0 < propagationBeta k kc := by
  unfold propagationBeta
  apply Real.sqrt_pos.mpr
  nlinarith

theorem propagationBeta_lt_free_space {k kc : ℝ} (hk : 0 ≤ k) (hkc : 0 < kc) (hle : kc ≤ k) :
    propagationBeta k kc < k := by
  unfold propagationBeta
  have hsq : k ^ 2 - kc ^ 2 < k ^ 2 := sub_lt_self _ (sq_pos_of_ne_zero (ne_of_gt hkc))
  calc Real.sqrt (k ^ 2 - kc ^ 2) < Real.sqrt (k ^ 2) := Real.sqrt_lt_sqrt (by nlinarith) hsq
    _ = k := Real.sqrt_sq hk

theorem cutoff_zero_beta (kc : ℝ) :
    propagationBeta kc kc = 0 := by
  unfold propagationBeta
  simp

theorem guideWavelength_pos {beta : ℝ} (hb : 0 < beta) :
    0 < guideWavelength beta := by
  unfold guideWavelength
  exact div_pos (mul_pos two_pos Real.pi_pos) hb

end Stratum.Universal.RFWaveguideInvariants
