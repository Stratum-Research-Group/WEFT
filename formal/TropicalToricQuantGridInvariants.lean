import Mathlib

/-!
  # Formal Verification of TropicalToricQuantGridInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of uniform toric quantization grids:
  exact zero snapping, half-step reconstruction error bound `≤ step / 2`,
  exact preservation of integer grid multiples `step * k`, and integer-shift
  equivariance `snap(x + step * k) = snap(x) + step * k`.
-/

namespace Stratum.Universal.TropicalToricQuantGridInvariants

/-- Snap a real value `x` to the nearest point on a uniform grid of spacing `step`. -/
noncomputable def snapToGrid (step x : ℝ) : ℝ :=
  step * (round (x / step) : ℝ)

/-- Zero always snaps to exact `0` on any uniform quantization grid. -/
theorem snapToGrid_zero (step : ℝ) :
    snapToGrid step 0 = 0 := by
  unfold snapToGrid
  simp

/-- Nearest-grid quantization error is at most `step / 2` whenever `step > 0`. -/
theorem snapToGrid_error_le_half_step (step x : ℝ) (h_step : 0 < step) :
    |snapToGrid step x - x| ≤ step / 2 := by
  unfold snapToGrid
  have h_ne : step ≠ 0 := ne_of_gt h_step
  have h_eq : step * (round (x / step) : ℝ) - x =
      step * ((round (x / step) : ℝ) - x / step) := by
    field_simp [h_ne]
  rw [h_eq, abs_mul, abs_of_pos h_step, abs_sub_comm]
  have h_round : |x / step - (round (x / step) : ℝ)| ≤ 1 / 2 :=
    abs_sub_round (x / step)
  calc
    step * |x / step - (round (x / step) : ℝ)|
        ≤ step * (1 / 2) := mul_le_mul_of_nonneg_left h_round (le_of_lt h_step)
    _ = step / 2 := by ring

/-- Exact grid points `step * k` are fixed points of `snapToGrid`. -/
theorem snapToGrid_exact_multiple (step : ℝ) (h_step : 0 < step) (k : ℤ) :
    snapToGrid step (step * (k : ℝ)) = step * (k : ℝ) := by
  unfold snapToGrid
  rw [mul_div_cancel_left₀ _ (ne_of_gt h_step), round_intCast]

/-- Shifting by an integer multiple of `step` shifts the snapped grid point identically. -/
theorem snapToGrid_add_int (step x : ℝ) (h_step : 0 < step) (k : ℤ) :
    snapToGrid step (x + step * (k : ℝ)) = snapToGrid step x + step * (k : ℝ) := by
  unfold snapToGrid
  have h_div : (x + step * (k : ℝ)) / step = x / step + (k : ℝ) := by
    rw [add_div, mul_div_cancel_left₀ _ (ne_of_gt h_step)]
  rw [h_div, round_add_intCast]
  push_cast
  ring

end Stratum.Universal.TropicalToricQuantGridInvariants
