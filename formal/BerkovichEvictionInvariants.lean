import Mathlib

/-!
  # Formal Verification of BerkovichEvictionInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of Berkovich ultrametric tree eviction:
  non-negativity of evicted cache weight, total weight conservation bound,
  monotonicity of eviction in the radius threshold `r`, and ultrametric ball nesting.
-/

namespace Stratum.Universal.BerkovichEvictionInvariants

/-- Node in a Berkovich ultrametric KV-cache tree with radius and importance weight. -/
structure BerkovichNode where
  radius : ℝ
  weight : ℝ
  h_r : 0 ≤ radius
  h_w : 0 ≤ weight

/-- Ultrametric closed ball membership predicate `dist ≤ centerRadius`. -/
noncomputable def ultrametricBallContains (centerRadius nodeDist : ℝ) : Bool :=
  @decide (nodeDist ≤ centerRadius) (Classical.propDecidable _)

/-- Total weight of nodes evicted below radius threshold `r`. -/
noncomputable def evictedWeight {n : ℕ} (r : ℝ) (nodes : Fin n → BerkovichNode) : ℝ :=
  ∑ i : Fin n,
    if @decide ((nodes i).radius < r) (Classical.propDecidable _) then (nodes i).weight else 0

/-- Total weight across all `n` nodes in the Berkovich cache. -/
def totalBerkovichWeight {n : ℕ} (nodes : Fin n → BerkovichNode) : ℝ :=
  ∑ i : Fin n, (nodes i).weight

/-- Evicted cache weight is always non-negative. -/
theorem evictedWeight_nonneg {n : ℕ} (r : ℝ) (nodes : Fin n → BerkovichNode) :
    0 ≤ evictedWeight r nodes := by
  unfold evictedWeight
  refine Finset.sum_nonneg fun i _ => ?_
  split_ifs
  · exact (nodes i).h_w
  · exact le_rfl

/-- Evicted weight never exceeds total Berkovich cache weight. -/
theorem evictedWeight_le_total {n : ℕ} (r : ℝ) (nodes : Fin n → BerkovichNode) :
    evictedWeight r nodes ≤ totalBerkovichWeight nodes := by
  unfold evictedWeight totalBerkovichWeight
  refine Finset.sum_le_sum fun i _ => ?_
  split_ifs
  · exact le_rfl
  · exact (nodes i).h_w

/-- Increasing the eviction radius threshold (`r₁ ≤ r₂`) never decreases evicted weight. -/
theorem evictedWeight_monotone {n : ℕ} {r₁ r₂ : ℝ} (hr : r₁ ≤ r₂)
    (nodes : Fin n → BerkovichNode) :
    evictedWeight r₁ nodes ≤ evictedWeight r₂ nodes := by
  unfold evictedWeight
  refine Finset.sum_le_sum fun i _ => ?_
  split_ifs with h1 h2 h2
  · exact le_rfl
  · simp only [decide_eq_true_eq] at h1 h2
    exact absurd (lt_of_lt_of_le h1 hr) h2
  · exact (nodes i).h_w
  · exact le_rfl

/-- Ultrametric closed balls are nested: `r₁ ≤ r₂` implies `B(x, r₁) ⊆ B(x, r₂)`. -/
theorem ultrametric_ball_nesting {r₁ r₂ d : ℝ} (hr : r₁ ≤ r₂)
    (h_in : ultrametricBallContains r₁ d = true) :
    ultrametricBallContains r₂ d = true := by
  unfold ultrametricBallContains at h_in ⊢
  simp only [decide_eq_true_eq] at h_in ⊢
  exact le_trans h_in hr

end Stratum.Universal.BerkovichEvictionInvariants
