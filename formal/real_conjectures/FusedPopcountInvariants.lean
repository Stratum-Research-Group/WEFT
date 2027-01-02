-- WEFT:PROTECTED (genuine Mathlib module; do not overwrite)
import Mathlib

namespace Weft.FusedPopcount

/-- Fused scale-and-bias epilogue output boundedness over `n`-element popcount match count `k ≤ n`. -/
theorem fused_popcount_epilogue_bound (α β : ℝ) (k n : ℝ) (hk0 : 0 ≤ k) (hkn : k ≤ n) :
    |α * (2 * k - n) + β| ≤ |α| * n + |β| := by
  have h_abs_net : |2 * k - n| ≤ n := by
    refine abs_le.mpr ⟨by linarith, by linarith⟩
  calc |α * (2 * k - n) + β|
      ≤ |α * (2 * k - n)| + |β| := abs_add_le _ _
    _ = |α| * |2 * k - n| + |β| := by rw [abs_mul]
    _ ≤ |α| * n + |β| := by
        have := mul_le_mul_of_nonneg_left h_abs_net (abs_nonneg α)
        linarith

end Weft.FusedPopcount
