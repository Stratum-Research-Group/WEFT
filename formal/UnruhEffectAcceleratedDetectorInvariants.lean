import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Unruh Effect Accelerated Detector Invariants

Formalizes the Unruh-Davies temperature relation T_U = ħ a / (2 π c k_B) > 0
for a uniformly accelerated Unruh-DeWitt detector with proper acceleration a > 0.
-/

namespace UnruhEffectAcceleratedDetectorInvariants

structure AcceleratedDetector where
  hbar : ℝ
  acceleration : ℝ
  twoPiCkB : ℝ
  h_hbar_pos : 0 < hbar
  h_accel_pos : 0 < acceleration
  h_denom_pos : 0 < twoPiCkB

noncomputable def unruhTemperature (D : AcceleratedDetector) : ℝ :=
  (D.hbar * D.acceleration) / D.twoPiCkB

/-- Unruh temperature is strictly positive for any strictly positive proper acceleration. -/
theorem unruh_temperature_pos (D : AcceleratedDetector) :
    0 < unruhTemperature D := by
  unfold unruhTemperature
  have hnum : 0 < D.hbar * D.acceleration := mul_pos D.h_hbar_pos D.h_accel_pos
  exact div_pos hnum D.h_denom_pos

/-- Doubling proper acceleration doubles the Unruh temperature. -/
theorem unruh_temperature_linear_in_accel (D : AcceleratedDetector) :
    ((D.hbar * (2 * D.acceleration)) / D.twoPiCkB) = 2 * unruhTemperature D := by
  unfold unruhTemperature
  ring

end UnruhEffectAcceleratedDetectorInvariants
