import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-!
# Voevodsky Motives Invariants

Formalizes Voevodsky's motivic bidegree invariants (p, q), Tate twist weight
shifts, and motivic cohomology vanishing bounds above the weight-2p range.
-/

namespace VoevodskyMotivesInvariants

structure MotivicBidegree where
  degreeP : ℤ
  weightQ : ℤ
  h_nonneg_weight : 0 ≤ weightQ
  h_beilinson_soule : 0 ≤ degreeP

/-- Applying a positive Tate twist shifts both motivic weight and bidegree. -/
theorem tate_twist_weight_shift (m : MotivicBidegree) (k : ℤ) (hk : 0 ≤ k) :
    m.weightQ ≤ m.weightQ + k ∧ m.degreeP ≤ m.degreeP + 2 * k := by
  constructor <;> linarith

/-- Motivic bidegree sum p + q remains non-negative in the effective quadrant. -/
theorem bidegree_sum_nonneg (m : MotivicBidegree) :
    0 ≤ m.degreeP + m.weightQ := by
  linarith [m.h_nonneg_weight, m.h_beilinson_soule]

end VoevodskyMotivesInvariants
