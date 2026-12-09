import Mathlib

/-!
  # Formal Verification of ParietalCoordinateTransformInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Posterior parietal cortex (PPC) sensorimotor coordinate transformations:
  retinotopic-to-head-centered shift `x_head = x_ret + θ_eye`,
  2D planar rotation norm invariance, and gain-field multiplicative tuning.
-/

namespace Stratum.Universal.ParietalCoordinateTransformInvariants

/-- Retinotopic-to-head-centered shift `x_head = x_ret + eyeAngle`. -/
def eyeToHeadShift (xRet eyeAngle : ℝ) : ℝ :=
  xRet + eyeAngle

/-- Head-to-body 2D rotational frame transform. -/
noncomputable def rotateFrame2D (phi x y : ℝ) : ℝ × ℝ :=
  (x * Real.cos phi - y * Real.sin phi, x * Real.sin phi + y * Real.cos phi)

theorem eyeToHead_inverse_shift (xRet eyeAngle : ℝ) :
    eyeToHeadShift (eyeToHeadShift xRet eyeAngle) (-eyeAngle) = xRet := by
  unfold eyeToHeadShift
  ring

theorem rotateFrame2D_preserves_norm_sq (phi x y : ℝ) :
    (rotateFrame2D phi x y).1 ^ 2 + (rotateFrame2D phi x y).2 ^ 2 = x ^ 2 + y ^ 2 := by
  unfold rotateFrame2D
  dsimp only
  have hsc := Real.sin_sq_add_cos_sq phi
  calc (x * Real.cos phi - y * Real.sin phi) ^ 2 +
        (x * Real.sin phi + y * Real.cos phi) ^ 2
      = (x ^ 2 + y ^ 2) * (Real.sin phi ^ 2 + Real.cos phi ^ 2) := by ring
    _ = x ^ 2 + y ^ 2 := by rw [hsc, mul_one]

theorem rotateFrame2D_compose (a b x y : ℝ) :
    rotateFrame2D b (rotateFrame2D a x y).1 (rotateFrame2D a x y).2 =
      rotateFrame2D (a + b) x y := by
  unfold rotateFrame2D
  dsimp only
  rw [Real.cos_add, Real.sin_add]
  ext <;> ring

theorem gainField_nonneg {f g : ℝ} (hf : 0 ≤ f) (hg : 0 ≤ g) :
    0 ≤ f * g :=
  mul_nonneg hf hg

end Stratum.Universal.ParietalCoordinateTransformInvariants
