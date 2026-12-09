import Mathlib

/-!
  # Formal Verification of BlandfordZnajekInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Blandford-Znajek electromagnetic jet power `P_BZ = κ Φ_BH² Ω_H²`,
  Kerr event horizon radius `r_+`, and irreducible mass extraction bounds.
-/

namespace Stratum.Universal.BlandfordZnajekInvariants

/-- Kerr black hole parameters with mass `M > 0` and spin `a` satisfying `|a| ≤ M`. -/
structure KerrBlackHole where
  mass : ℝ
  spin : ℝ
  mass_pos : 0 < mass
  subextremal : spin ^ 2 ≤ mass ^ 2

/-- Outer event horizon radius `r_+ = M + √(M² - a²)`. -/
noncomputable def horizonRadius (bh : KerrBlackHole) : ℝ :=
  bh.mass + Real.sqrt (bh.mass ^ 2 - bh.spin ^ 2)

/-- Blandford-Znajek jet power `P_BZ = κ * Φ_BH² * Ω_H²`. -/
def bzPower (kappa flux omegaH : ℝ) : ℝ :=
  kappa * flux ^ 2 * omegaH ^ 2

theorem horizonRadius_ge_mass (bh : KerrBlackHole) :
    bh.mass ≤ horizonRadius bh := by
  unfold horizonRadius
  exact le_add_of_nonneg_right (Real.sqrt_nonneg _)

theorem horizonRadius_le_schwarzschild (bh : KerrBlackHole) :
    horizonRadius bh ≤ 2 * bh.mass := by
  unfold horizonRadius
  have hsq : bh.mass ^ 2 - bh.spin ^ 2 ≤ bh.mass ^ 2 :=
    sub_le_self _ (sq_nonneg bh.spin)
  have hsqrt : Real.sqrt (bh.mass ^ 2 - bh.spin ^ 2) ≤ bh.mass := by
    calc Real.sqrt (bh.mass ^ 2 - bh.spin ^ 2)
        ≤ Real.sqrt (bh.mass ^ 2) := Real.sqrt_le_sqrt hsq
      _ = bh.mass := Real.sqrt_sq (le_of_lt bh.mass_pos)
  linarith

theorem bzPower_nonneg {kappa : ℝ} (hk : 0 ≤ kappa) (flux omegaH : ℝ) :
    0 ≤ bzPower kappa flux omegaH := by
  unfold bzPower
  exact mul_nonneg (mul_nonneg hk (sq_nonneg flux)) (sq_nonneg omegaH)

theorem bzPower_quad_flux {kappa : ℝ} (hk : 0 ≤ kappa) {f₁ f₂ omegaH : ℝ}
    (hf1 : 0 ≤ f₁) (h : f₁ ≤ f₂) :
    bzPower kappa f₁ omegaH ≤ bzPower kappa f₂ omegaH := by
  unfold bzPower
  have hsq : f₁ ^ 2 ≤ f₂ ^ 2 := by nlinarith
  exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hsq hk) (sq_nonneg omegaH)

end Stratum.Universal.BlandfordZnajekInvariants
