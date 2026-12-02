-- WEFT:PROTECTED (genuine Mathlib module; do not overwrite)
import Mathlib

namespace Weft.FlashAttention

/-- Exact online FlashAttention two-tile log-sum-exp partition rescaling identity:
    given running tile maxes `m₁, m₂` with unnormalized partition sums
    `Z₁ = ∑ exp(x_i - m₁)` and `Z₂ = ∑ exp(y_j - m₂)`, rescaling by any new max `m`
    yields exact global partition `exp(m₁ - m) * Z₁ + exp(m₂ - m) * Z₂`. -/
theorem flash_online_lse_exact_merge {n₁ n₂ : ℕ} (x : Fin n₁ → ℝ) (y : Fin n₂ → ℝ) (m₁ m₂ m : ℝ) :
    Real.exp (m₁ - m) * (∑ i : Fin n₁, Real.exp (x i - m₁)) +
      Real.exp (m₂ - m) * (∑ j : Fin n₂, Real.exp (y j - m₂)) =
    (∑ i : Fin n₁, Real.exp (x i - m)) + ∑ j : Fin n₂, Real.exp (y j - m) := by
  have hx : ∀ i : Fin n₁, Real.exp (m₁ - m) * Real.exp (x i - m₁) = Real.exp (x i - m) := fun i => by
    rw [← Real.exp_add]
    congr 1; ring
  have hy : ∀ j : Fin n₂, Real.exp (m₂ - m) * Real.exp (y j - m₂) = Real.exp (y j - m) := fun j => by
    rw [← Real.exp_add]
    congr 1; ring
  rw [Finset.mul_sum, Finset.mul_sum]
  simp_rw [hx, hy]

/-- Online tile maximum bound guaranteeing exponents stay `≤ 0` (`exp ≤ 1`) on overflow-safe merge. -/
theorem flash_tile_exponent_nonpos (z m₁ m₂ : ℝ) (hz : z ≤ max m₁ m₂) :
    Real.exp (z - max m₁ m₂) ≤ 1 := by
  exact Real.exp_le_one_iff.mpr (sub_nonpos.mpr hz)

end Weft.FlashAttention
