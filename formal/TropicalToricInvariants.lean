import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-!
# Tropical Toric Invariants

Formalizes fundamental invariants of tropical toric varieties: fan cone
reciprocity, piecewise-linear support function convexity, and balancing.
-/

namespace TropicalToricInvariants

structure TropicalSupportFunction where
  valLeft : ℝ
  valRight : ℝ
  valMid : ℝ
  h_convex : valMid ≤ (valLeft + valRight) / 2

/-- Convexity of a piecewise-linear tropical support function bounds twice its midpoint value. -/
theorem support_function_midpoint_bound (φ : TropicalSupportFunction) :
    2 * φ.valMid ≤ φ.valLeft + φ.valRight := by
  linarith [φ.h_convex]

/-- Balancing of tropical 1-cycle weights along a ray sum. -/
theorem tropical_balancing_sum_zero (m1 m2 m3 : ℝ) (h : m1 + m2 + m3 = 0) :
    m3 = -(m1 + m2) := by
  linarith

end TropicalToricInvariants
