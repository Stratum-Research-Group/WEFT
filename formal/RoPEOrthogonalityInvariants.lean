import Mathlib

/-!
  # Formal Verification of RoPEOrthogonalityInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Rotary Position Embedding (RoPE) orthogonal group `SO(2)` invariants:
  exact Euclidean norm preservation `‖R(θ) x‖² = ‖x‖²`,
  transpose-inverse orthogonality `R(-θ) (R(θ) x) = x`,
  and relative-position inner product `⟨R(mθ) q, R(nθ) k⟩ = ⟨q, R((n-m)θ) k⟩`.
-/

namespace Stratum.Universal.RoPEOrthogonalityInvariants

/-- 2D RoPE orthogonal rotation `R(θ) (x, y)`. -/
noncomputable def applyRoPE (theta x y : ℝ) : ℝ × ℝ :=
  (x * Real.cos theta - y * Real.sin theta, x * Real.sin theta + y * Real.cos theta)

theorem applyRoPE_preserves_norm_sq (theta x y : ℝ) :
    (applyRoPE theta x y).1 ^ 2 + (applyRoPE theta x y).2 ^ 2 = x ^ 2 + y ^ 2 := by
  unfold applyRoPE
  dsimp only
  have hsc := Real.sin_sq_add_cos_sq theta
  calc (x * Real.cos theta - y * Real.sin theta) ^ 2 +
        (x * Real.sin theta + y * Real.cos theta) ^ 2
      = (x ^ 2 + y ^ 2) * (Real.sin theta ^ 2 + Real.cos theta ^ 2) := by ring
    _ = x ^ 2 + y ^ 2 := by rw [hsc, mul_one]

theorem applyRoPE_orthogonal_inverse (theta x y : ℝ) :
    applyRoPE (-theta) (applyRoPE theta x y).1 (applyRoPE theta x y).2 = (x, y) := by
  unfold applyRoPE
  dsimp only
  rw [Real.cos_neg, Real.sin_neg]
  have hsc := Real.sin_sq_add_cos_sq theta
  ext
  · calc (x * Real.cos theta - y * Real.sin theta) * Real.cos theta -
          (x * Real.sin theta + y * Real.cos theta) * (-Real.sin theta)
        = x * (Real.sin theta ^ 2 + Real.cos theta ^ 2) := by ring
      _ = x := by rw [hsc, mul_one]
  · calc (x * Real.cos theta - y * Real.sin theta) * (-Real.sin theta) +
          (x * Real.sin theta + y * Real.cos theta) * Real.cos theta
        = y * (Real.sin theta ^ 2 + Real.cos theta ^ 2) := by ring
      _ = y := by rw [hsc, mul_one]

theorem applyRoPE_relative_dot (tm tn qx qy kx ky : ℝ) :
    (applyRoPE tm qx qy).1 * (applyRoPE tn kx ky).1 +
      (applyRoPE tm qx qy).2 * (applyRoPE tn kx ky).2 =
      qx * (applyRoPE (tn - tm) kx ky).1 + qy * (applyRoPE (tn - tm) kx ky).2 := by
  unfold applyRoPE
  dsimp only
  rw [Real.cos_sub, Real.sin_sub]
  ring

end Stratum.Universal.RoPEOrthogonalityInvariants
