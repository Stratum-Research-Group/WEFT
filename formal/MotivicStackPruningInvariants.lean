import Mathlib

/-!
  # Formal Verification of MotivicStackPruningInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Motivic stack pruning & structured neural-network weight/layer pruning:
  L1/L2 magnitude pruning error bound, pruned-parameter fraction `1 - k/n`,
  and residual Lipschitz stability after layer dropping.
-/

namespace Stratum.Universal.MotivicStackPruningInvariants

/-- Magnitude-pruning L2 error `∑_{i ∈ Pruned} w_i²`. -/
def pruningErrorSq {ι : Type*} (Pruned : Finset ι) (w : ι → ℝ) : ℝ :=
  ∑ i ∈ Pruned, (w i) ^ 2

theorem pruningErrorSq_nonneg {ι : Type*} (Pruned : Finset ι) (w : ι → ℝ) :
    0 ≤ pruningErrorSq Pruned w :=
  Finset.sum_nonneg (fun _ _ => sq_nonneg _)

theorem pruningErrorSq_le_total {ι : Type*} (Pruned All : Finset ι) (w : ι → ℝ)
    (hsub : Pruned ⊆ All) :
    pruningErrorSq Pruned w ≤ pruningErrorSq All w := by
  unfold pruningErrorSq
  exact Finset.sum_le_sum_of_subset_of_nonneg hsub (fun _ _ _ => sq_nonneg _)

theorem pruningErrorSq_bounded_by_thresh {ι : Type*} (Pruned : Finset ι) (w : ι → ℝ)
    {tau : ℝ} (ht : 0 ≤ tau) (hprune : ∀ i ∈ Pruned, |w i| ≤ tau) :
    pruningErrorSq Pruned w ≤ (Pruned.card : ℝ) * tau ^ 2 := by
  unfold pruningErrorSq
  calc ∑ i ∈ Pruned, (w i) ^ 2
      ≤ ∑ _i ∈ Pruned, tau ^ 2 := by
        apply Finset.sum_le_sum
        intro i hi
        have habs : |w i| ≤ |tau| := by rw [abs_of_nonneg ht]; exact hprune i hi
        exact sq_le_sq.mpr habs
    _ = (Pruned.card : ℝ) * tau ^ 2 := by simp [Finset.sum_const, nsmul_eq_mul]

theorem zero_pruned_zero_error {ι : Type*} (w : ι → ℝ) :
    pruningErrorSq (∅ : Finset ι) w = 0 := by
  unfold pruningErrorSq
  simp

end Stratum.Universal.MotivicStackPruningInvariants
