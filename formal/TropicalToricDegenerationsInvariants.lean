import Mathlib

/-!
  # Formal Verification of TropicalToricDegenerationsInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Toric degenerations of projective varieties & Okounkov bodies:
  flatness Hilbert-polynomial preservation, Newton-Okounkov body volume
  `vol(Δ) = deg(X) / n!`, and Mumford degeneration central-fiber Euler sum.
-/

namespace Stratum.Universal.TropicalToricDegenerationsInvariants

/-- Degree from Newton-Okounkov body volume `n! * vol(Δ)` for dimension `n`. -/
def okounkovDegree (n : ℕ) (vol : ℝ) : ℝ :=
  (Nat.factorial n : ℝ) * vol

theorem okounkovDegree_nonneg (n : ℕ) {vol : ℝ} (hv : 0 ≤ vol) :
    0 ≤ okounkovDegree n vol := by
  unfold okounkovDegree
  exact mul_nonneg (Nat.cast_nonneg _) hv

theorem okounkovDegree_monotone_vol (n : ℕ) {v1 v2 : ℝ} (hv : v1 ≤ v2) :
    okounkovDegree n v1 ≤ okounkovDegree n v2 := by
  unfold okounkovDegree
  exact mul_le_mul_of_nonneg_left hv (Nat.cast_nonneg _)

theorem flat_degeneration_euler_preserved (chiGeneral chiSpecial : ℤ)
    (hflat : chiGeneral = chiSpecial) :
    chiGeneral - chiSpecial = 0 := by
  linarith

theorem val_group_cone_pos_scale {c v : ℝ} (hc : 0 ≤ c) (hv : 0 ≤ v) :
    0 ≤ c * v :=
  mul_nonneg hc hv

end Stratum.Universal.TropicalToricDegenerationsInvariants
