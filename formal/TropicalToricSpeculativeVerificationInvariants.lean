import Mathlib

/-!
  # Formal Verification of TropicalToricSpeculativeVerificationInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of speculative token verification:
  rejection-sampling acceptance probability `min 1 (p / q) ∈ [0, 1]`,
  exact acceptance when `p = q`, and tropical log-likelihood acceptance
  margin `min 0 (logP - logQ) ≤ 0`.
-/

namespace Stratum.Universal.TropicalToricSpeculativeVerificationInvariants

/-- Speculative rejection-sampling acceptance probability `min 1 (p / q)`. -/
noncomputable def specAcceptProb (p q : ℝ) : ℝ :=
  min 1 (p / q)

/-- Tropical log-domain acceptance margin `min 0 (logP - logQ)`. -/
def tropSpecMargin (logP logQ : ℝ) : ℝ :=
  min 0 (logP - logQ)

/-- Speculative acceptance probability always lies in `[0, 1]` for `p ≥ 0, q > 0`. -/
theorem specAcceptProb_bounds (p q : ℝ) (hp : 0 ≤ p) (hq : 0 < q) :
    0 ≤ specAcceptProb p q ∧ specAcceptProb p q ≤ 1 := by
  unfold specAcceptProb
  exact ⟨le_min zero_le_one (div_nonneg hp (le_of_lt hq)), min_le_left 1 (p / q)⟩

/-- When draft and target probabilities match (`p = q > 0`), acceptance probability is `1`. -/
theorem specAcceptProb_exact_match (p : ℝ) (hp : 0 < p) :
    specAcceptProb p p = 1 := by
  unfold specAcceptProb
  rw [div_self (ne_of_gt hp), min_self]

/-- Tropical log-acceptance margin is always non-positive (`≤ 0`). -/
theorem tropSpecMargin_nonpos (logP logQ : ℝ) :
    tropSpecMargin logP logQ ≤ 0 :=
  min_le_left 0 (logP - logQ)

/-- Tropical log-acceptance margin equals `0` iff `logQ ≤ logP` (target dominates draft). -/
theorem tropSpecMargin_zero_iff (logP logQ : ℝ) :
    tropSpecMargin logP logQ = 0 ↔ logQ ≤ logP := by
  unfold tropSpecMargin
  rw [min_eq_left_iff]
  exact sub_nonneg

end Stratum.Universal.TropicalToricSpeculativeVerificationInvariants
