-- WEFT:PROTECTED (genuine Mathlib module; do not overwrite)
import Mathlib

namespace Weft.ZIDAS

/-- Zero-Overhead In-Register Dynamic Activation Scaling (ZIDAS) clipping-free guarantee:
    defining scale `s = M / Q_max` for peak magnitude `M ≥ |x_i|` and positive target `Q_max > 0`
    strictly bounds quantized magnitudes within `[-Q_max, Q_max]`. -/
theorem zidas_clipping_free_bound (x M Q_max : ℝ)
    (hQ : 0 < Q_max) (hM : 0 < M) (hx : |x| ≤ M) :
    |x / (M / Q_max)| ≤ Q_max := by
  have hs : 0 < M / Q_max := div_pos hM hQ
  rw [abs_div, abs_of_pos hs, div_le_iff₀ hs]
  have h_rhs : Q_max * (M / Q_max) = M := by
    have hqne : Q_max ≠ 0 := ne_of_gt hQ
    field_simp [hqne]
  rw [h_rhs]
  exact hx

end Weft.ZIDAS
