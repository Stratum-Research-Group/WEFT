import Mathlib

/-!
  # Formal Verification of MotivicAdamsGradientNormInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  AdamW / Adams-spectral-sequence gradient norm invariants:
  EMA second-moment positivity `v_t ≥ 0`, bias-corrected denominator bounds,
  and per-step update magnitude clipping `|m̂ / (√v̂ + ε)|`.
-/

namespace Stratum.Universal.MotivicAdamsGradientNormInvariants

/-- Adam second-moment EMA update `v_new = β₂ * v_old + (1 - β₂) * g²`. -/
def adamSecondMoment (beta2 vOld g : ℝ) : ℝ :=
  beta2 * vOld + (1 - beta2) * g ^ 2

/-- Bias-corrected Adam step `mHat / (√vHat + eps)`. -/
noncomputable def adamStep (mHat vHat eps : ℝ) : ℝ :=
  mHat / (Real.sqrt vHat + eps)

theorem adamSecondMoment_nonneg {beta2 vOld : ℝ}
    (hb0 : 0 ≤ beta2) (hb1 : beta2 ≤ 1) (hv : 0 ≤ vOld) (g : ℝ) :
    0 ≤ adamSecondMoment beta2 vOld g := by
  unfold adamSecondMoment
  have h1b : 0 ≤ 1 - beta2 := sub_nonneg.mpr hb1
  positivity

theorem adam_denom_pos (vHat : ℝ) {eps : ℝ} (heps : 0 < eps) :
    0 < Real.sqrt vHat + eps := by
  linarith [Real.sqrt_nonneg vHat]

theorem adamStep_bounded_by_eps {mHat vHat eps : ℝ} (heps : 0 < eps) :
    |adamStep mHat vHat eps| ≤ |mHat| / eps := by
  unfold adamStep
  have hden : eps ≤ Real.sqrt vHat + eps := le_add_of_nonneg_left (Real.sqrt_nonneg vHat)
  have hden_pos : 0 < Real.sqrt vHat + eps := adam_denom_pos vHat heps
  rw [abs_div, abs_of_pos hden_pos]
  exact div_le_div_of_nonneg_left (abs_nonneg mHat) heps hden

theorem gradient_norm_sq_nonneg {ι : Type*} (S : Finset ι) (g : ι → ℝ) :
    0 ≤ ∑ i ∈ S, g i ^ 2 :=
  Finset.sum_nonneg (fun _ _ => sq_nonneg _)

end Stratum.Universal.MotivicAdamsGradientNormInvariants
