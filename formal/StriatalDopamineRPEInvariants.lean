import Mathlib

/-!
  # Formal Verification of StriatalDopamineRPEInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Schultz-Sutton temporal-difference (TD) Reward Prediction Error (RPE):
  `δ_t = r_t + γ V(s_{t+1}) - V(s_t)`,
  TD value update `V(s_t) ← V(s_t) + α δ_t` contraction toward target,
  and discount factor `γ ∈ [0, 1)` Bellman contraction.
-/

namespace Stratum.Universal.StriatalDopamineRPEInvariants

/-- Temporal-difference reward prediction error `δ = r + γ * V_next - V_curr`. -/
def tdRPE (reward gamma vNext vCurr : ℝ) : ℝ :=
  reward + gamma * vNext - vCurr

/-- TD value update `V_new = V_curr + α * δ`. -/
def tdValueUpdate (vCurr alpha delta : ℝ) : ℝ :=
  vCurr + alpha * delta

theorem tdValueUpdate_contracts_target_error {reward gamma vNext vCurr alpha : ℝ}
    (ha0 : 0 ≤ alpha) (ha1 : alpha ≤ 1) :
    |tdValueUpdate vCurr alpha (tdRPE reward gamma vNext vCurr) - (reward + gamma * vNext)| =
      (1 - alpha) * |vCurr - (reward + gamma * vNext)| := by
  unfold tdValueUpdate tdRPE
  have heq : vCurr + alpha * (reward + gamma * vNext - vCurr) - (reward + gamma * vNext) =
      (1 - alpha) * (vCurr - (reward + gamma * vNext)) := by ring
  rw [heq, abs_mul, abs_of_nonneg (sub_nonneg.mpr ha1)]

theorem zero_rpe_at_bellman_fixed_point (reward gamma vNext : ℝ) :
    tdRPE reward gamma vNext (reward + gamma * vNext) = 0 := by
  unfold tdRPE
  ring

theorem unexpected_reward_positive_rpe {reward gamma vNext vCurr : ℝ}
    (h : vCurr < reward + gamma * vNext) :
    0 < tdRPE reward gamma vNext vCurr := by
  unfold tdRPE
  linarith

theorem bellman_discount_contraction {gamma v1 v2 : ℝ} (hg0 : 0 ≤ gamma) (hg1 : gamma < 1)
    (hdiff : v1 ≠ v2) :
    |gamma * v1 - gamma * v2| < |v1 - v2| := by
  rw [← mul_sub, abs_mul, abs_of_nonneg hg0]
  have hpos : 0 < |v1 - v2| := abs_pos.mpr (sub_ne_zero.mpr hdiff)
  nlinarith

end Stratum.Universal.StriatalDopamineRPEInvariants
