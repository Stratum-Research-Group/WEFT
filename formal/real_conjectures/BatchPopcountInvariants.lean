-- WEFT:PROTECTED (genuine Mathlib module; do not overwrite)
import Mathlib

namespace Weft.BatchPopcount

/-- Batched 4-row dot product energy bound: for bipolar vectors bounded by `n`,
    sum across a batch of 4 rows never exceeds `4 * n`. -/
theorem batch4_popcount_abs_sum_bound (y : Fin 4 → ℝ) (n : ℝ) (_hn : 0 ≤ n)
    (hy : ∀ b : Fin 4, |y b| ≤ n) :
    ∑ b : Fin 4, |y b| ≤ 4 * n := by
  calc ∑ b : Fin 4, |y b|
      ≤ ∑ _b : Fin 4, n := Finset.sum_le_sum (fun b _ => hy b)
    _ = 4 * n := by simp [Finset.sum_const, nsmul_eq_mul]

/-- Bilinearity of batched vector dot product across weight vector `w` and scaled inputs `c * x`. -/
theorem batch_dot_scale {n : ℕ} (w x : Fin n → ℝ) (c : ℝ) :
    ∑ i : Fin n, w i * (c * x i) = c * ∑ i : Fin n, w i * x i := by
  have h : ∀ i : Fin n, w i * (c * x i) = c * (w i * x i) := fun i => by ring
  simp_rw [h, ← Finset.mul_sum]

end Weft.BatchPopcount
