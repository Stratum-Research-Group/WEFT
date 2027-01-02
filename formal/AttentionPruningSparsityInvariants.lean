import Mathlib

/-!
  # Formal Verification of AttentionPruningSparsityInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of sparse attention weight pruning:
  kept-token cardinality bounds, non-negativity preservation, total weight
  contraction, and value-aggregation perturbation bounds.
-/

namespace Stratum.Universal.AttentionPruningSparsityInvariants

/-- Boolean keep-mask over `n` key/value positions. -/
abbrev AttentionMask (n : ℕ) := Fin n → Bool

/-- Apply sparse pruning mask `mask` to attention weights `w`. -/
def maskedWeights {n : ℕ} (w : Fin n → ℝ) (mask : AttentionMask n) (i : Fin n) : ℝ :=
  if mask i then w i else 0

/-- Number of unpruned (retained) key/value positions under `mask`. -/
def keptCount {n : ℕ} (mask : AttentionMask n) : ℕ :=
  (Finset.univ.filter fun i => mask i = true).card

/-- Retained token count never exceeds the sequence length `n`. -/
theorem keptCount_le_seqLen {n : ℕ} (mask : AttentionMask n) :
    keptCount mask ≤ n := by
  unfold keptCount
  calc
    (Finset.univ.filter fun i : Fin n => mask i = true).card
        ≤ (Finset.univ : Finset (Fin n)).card := Finset.card_filter_le _ _
    _ = n := Finset.card_fin n

/-- Pruning preserves non-negativity of attention weights. -/
theorem masked_weights_nonneg {n : ℕ} (w : Fin n → ℝ) (mask : AttentionMask n)
    (hw : ∀ i, 0 ≤ w i) (i : Fin n) :
    0 ≤ maskedWeights w mask i := by
  unfold maskedWeights
  cases mask i <;> simp [hw i]

/-- Total retained attention mass never exceeds the unpruned attention mass. -/
theorem masked_weights_sum_le {n : ℕ} (w : Fin n → ℝ) (mask : AttentionMask n)
    (hw : ∀ i, 0 ≤ w i) :
    ∑ i : Fin n, maskedWeights w mask i ≤ ∑ i : Fin n, w i := by
  unfold maskedWeights
  apply Finset.sum_le_sum
  intro i _
  cases mask i <;> simp [hw i]

/-- Output perturbation of attention value aggregation under pruning is bounded by
    `M * (∑ w - ∑ maskedWeights w mask)` whenever `∀ i, |v i| ≤ M`. -/
theorem pruning_value_error_bound {n : ℕ} (w v : Fin n → ℝ) (mask : AttentionMask n) (M : ℝ)
    (hw : ∀ i, 0 ≤ w i) (hv : ∀ i, |v i| ≤ M) :
    |∑ i : Fin n, w i * v i - ∑ i : Fin n, maskedWeights w mask i * v i| ≤
      M * (∑ i : Fin n, w i - ∑ i : Fin n, maskedWeights w mask i) := by
  have h_eq : ∑ i : Fin n, w i * v i - ∑ i : Fin n, maskedWeights w mask i * v i =
      ∑ i : Fin n, (w i - maskedWeights w mask i) * v i := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    ring
  have h_diff_nonneg : ∀ i, 0 ≤ w i - maskedWeights w mask i := by
    intro i
    unfold maskedWeights
    cases mask i <;> simp [hw i]
  have h_rhs : M * (∑ i : Fin n, w i - ∑ i : Fin n, maskedWeights w mask i) =
      ∑ i : Fin n, (w i - maskedWeights w mask i) * M := by
    rw [← Finset.sum_sub_distrib, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => mul_comm M _
  rw [h_eq, h_rhs]
  calc
    |∑ i : Fin n, (w i - maskedWeights w mask i) * v i|
        ≤ ∑ i : Fin n, |(w i - maskedWeights w mask i) * v i| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ i : Fin n, (w i - maskedWeights w mask i) * |v i| := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [abs_mul, abs_of_nonneg (h_diff_nonneg i)]
    _ ≤ ∑ i : Fin n, (w i - maskedWeights w mask i) * M := by
        refine Finset.sum_le_sum fun i _ =>
          mul_le_mul_of_nonneg_left (hv i) (h_diff_nonneg i)

end Stratum.Universal.AttentionPruningSparsityInvariants
