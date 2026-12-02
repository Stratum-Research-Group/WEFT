import Mathlib

/-!
  # Formal Verification of AdapterSparsificationBounds (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of magnitude-based adapter sparsification:
  coordinate magnitude contraction, L1 pruning error bounds, monotonicity of
  sparse non-negative dot products, and dot-product perturbation bounds.
-/

namespace Stratum.Universal.AdapterSparsificationBounds

/-- Magnitude-threshold pruning of a scalar weight `w` with threshold `τ`. -/
noncomputable def pruneBelow (τ w : ℝ) : ℝ :=
  if |w| < τ then 0 else w

/-- Coordinate-wise magnitude pruning of an adapter vector `v`. -/
noncomputable def pruneVec {n : ℕ} (τ : ℝ) (v : Fin n → ℝ) (i : Fin n) : ℝ :=
  pruneBelow τ (v i)

/-- Standard Euclidean inner product on `Fin n → ℝ`. -/
def dotProd {n : ℕ} (u v : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, u i * v i

/-- L1 norm on `Fin n → ℝ`. -/
def l1Norm {n : ℕ} (v : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, |v i|

/-- Pruning never increases coordinate magnitude: `|pruneBelow τ w| ≤ |w|`. -/
theorem pruned_val_le_original (τ w : ℝ) :
    |pruneBelow τ w| ≤ |w| := by
  unfold pruneBelow
  split_ifs
  · simp [abs_nonneg w]
  · exact le_rfl

/-- Coordinate pruning error is bounded by threshold `τ` whenever `0 ≤ τ`. -/
theorem pruned_coord_error_le (τ w : ℝ) (hτ : 0 ≤ τ) :
    |pruneBelow τ w - w| ≤ τ := by
  unfold pruneBelow
  split_ifs with h
  · simpa using le_of_lt h
  · simpa using hτ

/-- Cumulative L1 pruning error never exceeds the original L1 norm of the adapter. -/
theorem cumulative_pruning_error_le_total {n : ℕ} (τ : ℝ) (v : Fin n → ℝ) :
    l1Norm (fun i => pruneVec τ v i - v i) ≤ l1Norm v := by
  unfold l1Norm pruneVec pruneBelow
  apply Finset.sum_le_sum
  intro i _
  dsimp only
  split_ifs
  · simp
  · simp [abs_nonneg]

/-- For non-negative activations `u` and weights `v`, sparse dot product is ≤ dense dot product. -/
theorem sparse_dot_monotonic {n : ℕ} (τ : ℝ) (u v : Fin n → ℝ)
    (hu : ∀ i, 0 ≤ u i) (hv : ∀ i, 0 ≤ v i) :
    dotProd u (pruneVec τ v) ≤ dotProd u v := by
  unfold dotProd pruneVec pruneBelow
  apply Finset.sum_le_sum
  intro i _
  split_ifs
  · rw [mul_zero]
    exact mul_nonneg (hu i) (hv i)
  · exact le_rfl

/-- Sparse-vs-dense dot product perturbation is bounded by `τ * ‖u‖₁` when `0 ≤ τ`. -/
theorem pruned_dot_error_bound {n : ℕ} (τ : ℝ) (u v : Fin n → ℝ) (hτ : 0 ≤ τ) :
    |dotProd u (pruneVec τ v) - dotProd u v| ≤ τ * l1Norm u := by
  unfold dotProd l1Norm
  have h_eq : ∑ i : Fin n, u i * pruneVec τ v i - ∑ i : Fin n, u i * v i =
      ∑ i : Fin n, u i * (pruneVec τ v i - v i) := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    ring
  rw [h_eq, Finset.mul_sum]
  calc
    |∑ i : Fin n, u i * (pruneVec τ v i - v i)|
        ≤ ∑ i : Fin n, |u i * (pruneVec τ v i - v i)| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ i : Fin n, |u i| * |pruneVec τ v i - v i| := by
        refine Finset.sum_congr rfl fun i _ => abs_mul _ _
    _ ≤ ∑ i : Fin n, τ * |u i| := by
        refine Finset.sum_le_sum fun i _ => ?_
        rw [mul_comm τ |u i|]
        exact mul_le_mul_of_nonneg_left (pruned_coord_error_le τ (v i) hτ) (abs_nonneg (u i))

end Stratum.Universal.AdapterSparsificationBounds
