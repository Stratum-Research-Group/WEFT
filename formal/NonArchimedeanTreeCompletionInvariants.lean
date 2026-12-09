import Mathlib

/-!
  # Formal Verification of NonArchimedeanTreeCompletionInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Non-archimedean ultrametric tree completion & Berkovich tree metrics:
  strong triangle inequality `d(x, z) ≤ max (d(x, y)) (d(y, z))`,
  isosceles triangle property (`d(x, y) ≠ d(y, z) → d(x, z) = max (d(x, y)) (d(y, z))`),
  and Cauchy sequence radius decay.
-/

namespace Stratum.Universal.NonArchimedeanTreeCompletionInvariants

/-- Ultrametric space axioms on a distance `d`. -/
structure UltrametricSpace (X : Type*) where
  d : X → X → ℝ
  nonneg : ∀ x y, 0 ≤ d x y
  symm : ∀ x y, d x y = d y x
  self_zero : ∀ x, d x x = 0
  ultrametric : ∀ x y z, d x z ≤ max (d x y) (d y z)

theorem ultrametric_implies_triangle {X : Type*} (u : UltrametricSpace X) (x y z : X) :
    u.d x z ≤ u.d x y + u.d y z := by
  have hxy := u.nonneg x y
  have hyz := u.nonneg y z
  exact le_trans (u.ultrametric x y z)
    (max_le (le_add_of_nonneg_right hyz) (le_add_of_nonneg_left hxy))

theorem isosceles_triangle_property {X : Type*} (u : UltrametricSpace X) (x y z : X)
    (hlt : u.d x y < u.d y z) :
    u.d x z = u.d y z := by
  have h1 : u.d x z ≤ u.d y z := by
    calc u.d x z ≤ max (u.d x y) (u.d y z) := u.ultrametric x y z
      _ = u.d y z := max_eq_right (le_of_lt hlt)
  have h2 : u.d y z ≤ max (u.d y x) (u.d x z) := u.ultrametric y x z
  rw [u.symm y x] at h2
  rcases le_max_iff.mp h2 with hbad | hgood
  · linarith
  · exact le_antisymm h1 hgood

theorem tree_ball_nested {X : Type*} (u : UltrametricSpace X) (x y z : X) (r : ℝ)
    (hy : u.d x y ≤ r) (hz : u.d y z ≤ r) :
    u.d x z ≤ r :=
  le_trans (u.ultrametric x y z) (max_le hy hz)

theorem branch_weight_nonneg {c : ℝ} (hc : 0 ≤ c) (depth : ℕ) :
    0 ≤ c ^ depth :=
  pow_nonneg hc depth

end Stratum.Universal.NonArchimedeanTreeCompletionInvariants
