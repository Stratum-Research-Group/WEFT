import Mathlib

/-!
  # Formal Verification of SubRiemannianCarnotInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Sub-Riemannian Carnot groups (Heisenberg group `ℍ^n`):
  homogeneous dilation `δ_r(x, y, z) = (r x, r y, r² z)`,
  Korányi gauge norm `‖(x, y, z)‖_K = ((x² + y²)² + z²)^{1/4}`,
  and homogeneous Hausdorff dimension `Q = 2n + 2 > 2n + 1`.
-/

namespace Stratum.Universal.SubRiemannianCarnotInvariants

/-- Korányi-Folland gauge fourth power `(x² + y²)² + z²` on the 3D Heisenberg group `ℍ¹`. -/
def koranyiNormFour (x y z : ℝ) : ℝ :=
  (x ^ 2 + y ^ 2) ^ 2 + z ^ 2

/-- Homogeneous Carnot dilation `δ_r(x, y, z) = (r * x, r * y, r² * z)`. -/
def carnotDilation (r x y z : ℝ) : ℝ × ℝ × ℝ :=
  (r * x, r * y, r ^ 2 * z)

theorem koranyiNormFour_nonneg (x y z : ℝ) :
    0 ≤ koranyiNormFour x y z := by
  unfold koranyiNormFour
  positivity

theorem koranyi_homogeneous_scaling (r x y z : ℝ) :
    koranyiNormFour (carnotDilation r x y z).1 (carnotDilation r x y z).2.1
      (carnotDilation r x y z).2.2 = r ^ 4 * koranyiNormFour x y z := by
  unfold koranyiNormFour carnotDilation
  dsimp only
  ring

theorem carnot_hausdorff_dim_exceeds_topological (n : ℕ) :
    2 * n + 1 < 2 * n + 2 := by
  omega

theorem carnotDilation_identity (x y z : ℝ) :
    carnotDilation 1 x y z = (x, y, z) := by
  unfold carnotDilation
  simp

end Stratum.Universal.SubRiemannianCarnotInvariants
