import Mathlib

/-!
  # Formal Verification of SpeculativeAcceptanceEquivalence (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Exact distributional equivalence of speculative rejection sampling:
  target probability `p(x)` equals accepted draft mass `q(x) min(1, p(x)/q(x))`
  plus residual resampling mass `(1 - α) * p_res(x) = max(0, p(x) - q(x))`.
-/

namespace Stratum.Universal.SpeculativeAcceptanceEquivalence

/-- Accepted probability `q * min(1, p / q)` for `q > 0`. -/
noncomputable def acceptedProb (p q : ℝ) : ℝ :=
  q * min 1 (p / q)

/-- Residual unnormalized mass `max 0 (p - q)`. -/
def residualMass (p q : ℝ) : ℝ :=
  max 0 (p - q)

theorem acceptedProb_eq_min {p q : ℝ} (hq : 0 < q) :
    acceptedProb p q = min p q := by
  unfold acceptedProb
  rcases le_total p q with h | h
  · have hdiv : p / q ≤ 1 := (div_le_one hq).mpr h
    rw [min_eq_right hdiv, min_eq_left h, mul_div_cancel₀ p (ne_of_gt hq)]
  · have hdiv : 1 ≤ p / q := (one_le_div hq).mpr h
    rw [min_eq_left hdiv, min_eq_right h, mul_one]

theorem exact_speculative_sampling_equivalence {p q : ℝ} (hq : 0 < q) :
    acceptedProb p q + residualMass p q = p := by
  rw [acceptedProb_eq_min hq]
  unfold residualMass
  rcases le_total p q with h | h
  · rw [min_eq_left h, max_eq_left (sub_nonpos.mpr h), add_zero]
  · rw [min_eq_right h, max_eq_right (sub_nonneg.mpr h)]
    ring

theorem residualMass_nonneg (p q : ℝ) :
    0 ≤ residualMass p q :=
  le_max_left 0 _

theorem identical_distributions_zero_residual (p : ℝ) :
    residualMass p p = 0 := by
  unfold residualMass
  simp

end Stratum.Universal.SpeculativeAcceptanceEquivalence
