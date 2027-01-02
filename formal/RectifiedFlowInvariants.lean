import Mathlib

/-!
  # Formal Verification of RectifiedFlowInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Rectified Flow (Liu et al.) straight-path ODE transport:
  linear interpolation `X_t = (1 - t) X_0 + t X_1`, constant velocity
  `v_t = X_1 - X_0`, and transport-cost convexity `E[‖X_1 - X_0‖²]`.
-/

namespace Stratum.Universal.RectifiedFlowInvariants

/-- Linear rectified-flow interpolation `X_t = (1 - t) * x₀ + t * x₁`. -/
def rectifiedPath (t x0 x1 : ℝ) : ℝ :=
  (1 - t) * x0 + t * x1

theorem rectifiedPath_endpoints (x0 x1 : ℝ) :
    rectifiedPath 0 x0 x1 = x0 ∧ rectifiedPath 1 x0 x1 = x1 := by
  unfold rectifiedPath
  constructor <;> ring

theorem rectifiedPath_constant_velocity (t₁ t₂ x0 x1 : ℝ) :
    rectifiedPath t₂ x0 x1 - rectifiedPath t₁ x0 x1 = (t₂ - t₁) * (x1 - x0) := by
  unfold rectifiedPath
  ring

theorem rectifiedPath_convex_bounds {t x0 x1 lo hi : ℝ}
    (ht0 : 0 ≤ t) (ht1 : t ≤ 1)
    (h0 : lo ≤ x0 ∧ x0 ≤ hi) (h1 : lo ≤ x1 ∧ x1 ≤ hi) :
    lo ≤ rectifiedPath t x0 x1 ∧ rectifiedPath t x0 x1 ≤ hi := by
  unfold rectifiedPath
  have h1t : 0 ≤ 1 - t := sub_nonneg.mpr ht1
  constructor
  · nlinarith [h0.1, h1.1]
  · nlinarith [h0.2, h1.2]

theorem rectifiedFlow_loss_nonneg (vPred x0 x1 : ℝ) :
    0 ≤ (vPred - (x1 - x0)) ^ 2 :=
  sq_nonneg _

end Stratum.Universal.RectifiedFlowInvariants
