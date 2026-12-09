import Mathlib

/-!
  # Formal Verification of DeligneMumfordSpeculationInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Deligne-Mumford moduli space of stable curves `M̄_{g,n}`:
  Euler characteristic stability condition `2g - 2 + n > 0`, boundary divisor
  dimension counting `3g - 3 + n`, and nodal clutching additivity.
-/

namespace Stratum.Universal.DeligneMumfordSpeculationInvariants

/-- Stability condition `2 * g + n ≥ 3` (equivalently `2g - 2 + n > 0`)
    for a pointed genus-`g` curve with `n` marked points. -/
def isStableCurve (g n : ℕ) : Prop :=
  3 ≤ 2 * g + n

/-- Complex dimension `3g - 3 + n` of the moduli space `M̄_{g,n}` for stable `(g, n)`. -/
def moduliDimension (g n : ℕ) : ℤ :=
  3 * (g : ℤ) - 3 + (n : ℤ)

theorem stable_implies_moduliDimension_nonneg {g n : ℕ} (h : isStableCurve g n) :
    0 ≤ moduliDimension g n := by
  unfold isStableCurve at h
  unfold moduliDimension
  omega

theorem genus_zero_requires_three_points {n : ℕ} :
    isStableCurve 0 n ↔ 3 ≤ n := by
  unfold isStableCurve
  omega

theorem genus_one_requires_one_point {n : ℕ} :
    isStableCurve 1 n ↔ 1 ≤ n := by
  unfold isStableCurve
  omega

theorem separating_clutching_preserves_dimension {g₁ g₂ n₁ n₂ : ℕ} :
    moduliDimension g₁ (n₁ + 1) + moduliDimension g₂ (n₂ + 1) + 1 =
      moduliDimension (g₁ + g₂) (n₁ + n₂) := by
  unfold moduliDimension
  push_cast
  ring

end Stratum.Universal.DeligneMumfordSpeculationInvariants
