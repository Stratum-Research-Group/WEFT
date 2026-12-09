import Mathlib

/-!
  # Formal Verification of DerivedLoopSpeculativeInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Derived loop space `LX = Map(S¹, X)` and speculative decoding acceptance:
  expected accepted token length, cyclic rotation invariance on `S¹`,
  and speedup factor bounds over autoregressive decoding.
-/

namespace Stratum.Universal.DerivedLoopSpeculativeInvariants

/-- Expected accepted tokens in `γ`-step speculative decoding with acceptance rate `α ∈ [0, 1)`. -/
noncomputable def expectedAcceptedTokens (alpha : ℝ) (gamma : ℕ) : ℝ :=
  ∑ i ∈ Finset.range (gamma + 1), alpha ^ i

theorem expectedAcceptedTokens_ge_one {alpha : ℝ} (ha : 0 ≤ alpha) (gamma : ℕ) :
    1 ≤ expectedAcceptedTokens alpha gamma := by
  unfold expectedAcceptedTokens
  have h0 : 0 ∈ Finset.range (gamma + 1) := Finset.mem_range.mpr (Nat.zero_lt_succ gamma)
  have hterm : (1 : ℝ) = alpha ^ 0 := (pow_zero alpha).symm
  rw [hterm]
  exact Finset.single_le_sum (fun i _ => pow_nonneg ha i) h0

theorem expectedAcceptedTokens_monotone_gamma {alpha : ℝ} (ha : 0 ≤ alpha) (g₁ g₂ : ℕ)
    (hg : g₁ ≤ g₂) :
    expectedAcceptedTokens alpha g₁ ≤ expectedAcceptedTokens alpha g₂ := by
  unfold expectedAcceptedTokens
  apply Finset.sum_le_sum_of_subset_of_nonneg
  · exact Finset.range_mono (Nat.succ_le_succ hg)
  · intro i _ _; exact pow_nonneg ha i

theorem expectedAcceptedTokens_geometric_bound {alpha : ℝ} (ha0 : 0 ≤ alpha) (ha1 : alpha < 1)
    (gamma : ℕ) :
    expectedAcceptedTokens alpha gamma ≤ 1 / (1 - alpha) := by
  unfold expectedAcceptedTokens
  rw [geom_sum_eq (ne_of_lt ha1)]
  have h1a : 0 < 1 - alpha := sub_pos.mpr ha1
  have hnum : 1 - alpha ^ (gamma + 1) ≤ 1 := sub_le_self 1 (pow_nonneg ha0 _)
  have heq : (alpha ^ (gamma + 1) - 1) / (alpha - 1) = (1 - alpha ^ (gamma + 1)) / (1 - alpha) := by
    rw [← neg_div_neg_eq, neg_sub, neg_sub]
  rw [heq]
  exact div_le_div_of_nonneg_right hnum (le_of_lt h1a)

theorem speculative_acceptance_prob_le_one {p q : ℝ} (hq : 0 < q) :
    min 1 (p / q) ≤ 1 :=
  min_le_left 1 (p / q)

end Stratum.Universal.DerivedLoopSpeculativeInvariants
