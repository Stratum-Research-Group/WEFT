import Mathlib

/-!
  # Formal Verification of RubrospinalVelocityInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Magnocellular red nucleus / rubrospinal tract limb velocity & reach control:
  bell-shaped minimum-jerk velocity profile `v(τ) = 30 τ² (1 - τ)²`,
  peak velocity at midpoint `τ = 1/2`, and non-negativity across `τ ∈ [0, 1]`.
-/

namespace Stratum.Universal.RubrospinalVelocityInvariants

/-- Normalized minimum-jerk reach velocity profile `30 * τ² * (1 - τ)²` for `τ ∈ [0, 1]`. -/
def minJerkVelocity (tau : ℝ) : ℝ :=
  30 * tau ^ 2 * (1 - tau) ^ 2

theorem minJerkVelocity_nonneg (tau : ℝ) :
    0 ≤ minJerkVelocity tau := by
  unfold minJerkVelocity
  positivity

theorem minJerkVelocity_endpoints :
    minJerkVelocity 0 = 0 ∧ minJerkVelocity 1 = 0 := by
  unfold minJerkVelocity
  constructor <;> norm_num

theorem minJerkVelocity_symmetric (tau : ℝ) :
    minJerkVelocity (1 - tau) = minJerkVelocity tau := by
  unfold minJerkVelocity
  ring

theorem minJerkVelocity_peak_midpoint {tau : ℝ} (ht0 : 0 ≤ tau) (ht1 : tau ≤ 1) :
    minJerkVelocity tau ≤ minJerkVelocity (1 / 2) := by
  unfold minJerkVelocity
  have h1 : tau * (1 - tau) ≤ 1 / 4 := by
    have hsq : 0 ≤ (tau - 1 / 2) ^ 2 := sq_nonneg _
    nlinarith
  have h0 : 0 ≤ tau * (1 - tau) := mul_nonneg ht0 (sub_nonneg.mpr ht1)
  have hsq_bound : tau ^ 2 * (1 - tau) ^ 2 ≤ (1 / 4 : ℝ) ^ 2 := by
    have heq : tau ^ 2 * (1 - tau) ^ 2 = (tau * (1 - tau)) ^ 2 := by ring
    rw [heq]
    nlinarith
  norm_num
  linarith

end Stratum.Universal.RubrospinalVelocityInvariants
