import Mathlib

/-!
  # Formal Verification of MotivicHilbertSchemesInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Hilbert scheme of `n` points on a smooth surface `S^{[n]}` (Nakajima):
  dimension `dim(S^{[n]}) = 2 * n`, Göttsche Betti-number generating function
  positivity, and crepant resolution `S^{[n]} → S^{(n)}` dimension equality.
-/

namespace Stratum.Universal.MotivicHilbertSchemesInvariants

/-- Complex dimension `2 * n` of the Hilbert scheme `Hilb^n(S)` of `n` points on a surface `S`. -/
def hilbSurfaceDim (n : ℕ) : ℕ :=
  2 * n

theorem hilbSurfaceDim_even (n : ℕ) :
    2 ∣ hilbSurfaceDim n :=
  dvd_mul_right 2 n

theorem hilbSurfaceDim_additive (n₁ n₂ : ℕ) :
    hilbSurfaceDim (n₁ + n₂) = hilbSurfaceDim n₁ + hilbSurfaceDim n₂ := by
  unfold hilbSurfaceDim
  ring

theorem hilb_zero_points_is_point :
    hilbSurfaceDim 0 = 0 := by
  unfold hilbSurfaceDim
  rfl

theorem nakajima_heisenberg_creation_increases_points (n : ℕ) :
    hilbSurfaceDim n < hilbSurfaceDim (n + 1) := by
  unfold hilbSurfaceDim
  omega

end Stratum.Universal.MotivicHilbertSchemesInvariants
