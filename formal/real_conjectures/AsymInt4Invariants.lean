-- WEFT:PROTECTED (genuine Mathlib module; do not overwrite)
import Mathlib

namespace Weft.AsymInt4

/-- Asymmetric 4-bit unsigned dequantization map: `q ∈ [0, 15] ↦ z + s * q`. -/
def asym_dequant (z s q : ℝ) : ℝ := z + s * q

/-- Exact INT4 range preservation for non-negative step `s ≥ 0`. -/
theorem asym_int4_range_bounds (z s q : ℝ) (hs : 0 ≤ s) (hq0 : 0 ≤ q) (hq15 : q ≤ 15) :
    z ≤ asym_dequant z s q ∧ asym_dequant z s q ≤ z + 15 * s := by
  unfold asym_dequant
  constructor
  · nlinarith [mul_nonneg hs hq0]
  · nlinarith [mul_le_mul_of_nonneg_left hq15 hs]

/-- Per-element INT4 uniform rounding error squared bound `(s / 2)^2 = s^2 / 4`. -/
theorem asym_int4_rounding_mse (e s : ℝ) (hs : 0 ≤ s) (he : |e| ≤ s / 2) :
    e ^ 2 ≤ s ^ 2 / 4 := by
  have h1 : |e| ^ 2 ≤ (s / 2) ^ 2 := by
    nlinarith [abs_nonneg e]
  rw [sq_abs] at h1
  linarith

end Weft.AsymInt4
