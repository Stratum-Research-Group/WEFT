import Mathlib

/-!
  # Formal Verification of TropicalBergmanMoEInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of Bergman-fan matroid MoE routing:
  active-cone rank bounds, exact zero-sum logit centering, and shift
  invariance of centered Bergman routing logits.
-/

namespace Stratum.Universal.TropicalBergmanMoEInvariants

/-- Matroid rank and ground-set size for Bergman-fan MoE expert selection. -/
structure MatroidRankBudget where
  rank : ℕ
  groundSize : ℕ
  h_rg : rank ≤ groundSize

/-- Active Bergman-fan cone dimension equals the matroid rank. -/
def bergmanActiveConeDim (b : MatroidRankBudget) : ℕ :=
  b.rank

/-- Mean-centered routing logit `logits[i] - (∑ logits) / k`. -/
noncomputable def bergmanGateScore {k : ℕ} (logits : Fin k → ℝ) (i : Fin k) : ℝ :=
  logits i - (∑ j : Fin k, logits j) / (k : ℝ)

/-- Active Bergman cone dimension never exceeds the ground-set expert count. -/
theorem bergmanActiveConeDim_le_ground (b : MatroidRankBudget) :
    bergmanActiveConeDim b ≤ b.groundSize :=
  b.h_rg

/-- Mean-centered Bergman routing logits always sum to exact `0` for `k > 0`. -/
theorem bergmanGateScore_sum_zero {k : ℕ} (hk : 0 < k) (logits : Fin k → ℝ) :
    ∑ i : Fin k, bergmanGateScore logits i = 0 := by
  unfold bergmanGateScore
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_fin, nsmul_eq_mul]
  have hk_ne : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hk)
  rw [mul_div_cancel₀ _ hk_ne, sub_self]

/-- Adding a constant bias `c` to all routing logits leaves centered Bergman scores invariant. -/
theorem bergmanGateScore_shift_invariant {k : ℕ} (hk : 0 < k) (logits : Fin k → ℝ)
    (c : ℝ) (i : Fin k) :
    bergmanGateScore (fun j => logits j + c) i = bergmanGateScore logits i := by
  unfold bergmanGateScore
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_fin, nsmul_eq_mul]
  have hk_ne : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hk)
  rw [add_div, mul_div_cancel_left₀ c hk_ne]
  ring

end Stratum.Universal.TropicalBergmanMoEInvariants
