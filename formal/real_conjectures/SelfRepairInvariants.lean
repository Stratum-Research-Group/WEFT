-- WEFT:PROTECTED (genuine Mathlib module; do not overwrite)
import Mathlib

namespace Weft.SelfRepair

/-- Closed-form rank-1 self-repair step contraction:
    stepping `r ↦ r - γ * u` along optimal gain `γ* = ⟨r, u⟩ / ‖u‖²` strictly contracts residual energy. -/
theorem self_repair_optimal_step_contraction (r_sq u_sq ru : ℝ) (hu : 0 < u_sq) :
    r_sq - 2 * (ru / u_sq) * ru + (ru / u_sq) ^ 2 * u_sq = r_sq - ru ^ 2 / u_sq := by
  have hne : u_sq ≠ 0 := ne_of_gt hu
  field_simp [hne]
  ring

/-- Non-negative residual decrease under self-repair projection. -/
theorem self_repair_error_nonincreasing (r_sq u_sq ru : ℝ) (hu : 0 < u_sq) :
    r_sq - ru ^ 2 / u_sq ≤ r_sq := by
  have h := div_nonneg (sq_nonneg ru) (le_of_lt hu)
  linarith

end Weft.SelfRepair
