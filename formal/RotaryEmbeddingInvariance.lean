import Mathlib

/-!
  # Formal Verification of RotaryEmbeddingInvariance (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Rotary Position Embedding (RoPE) translation-invariance of attention logits:
  `⟨R(mθ) q, R(nθ) k⟩` depends only on relative offset `n - m`,
  zero-offset identity `R(0) = I`, and composition homomorphism `R(a) R(b) = R(a + b)`.
-/

namespace Stratum.Universal.RotaryEmbeddingInvariance

/-- 2D rotary embedding transformation `R(θ)`. -/
noncomputable def rot2D (theta x y : ℝ) : ℝ × ℝ :=
  (x * Real.cos theta - y * Real.sin theta, x * Real.sin theta + y * Real.cos theta)

theorem rot2D_zero (x y : ℝ) :
    rot2D 0 x y = (x, y) := by
  unfold rot2D
  simp

theorem rot2D_homomorphism (a b x y : ℝ) :
    rot2D b (rot2D a x y).1 (rot2D a x y).2 = rot2D (a + b) x y := by
  unfold rot2D
  dsimp only
  rw [Real.cos_add, Real.sin_add]
  ext <;> ring

theorem rot2D_translation_invariant_dot (shift m n qx qy kx ky : ℝ) :
    (rot2D (m + shift) qx qy).1 * (rot2D (n + shift) kx ky).1 +
      (rot2D (m + shift) qx qy).2 * (rot2D (n + shift) kx ky).2 =
      (rot2D m qx qy).1 * (rot2D n kx ky).1 +
      (rot2D m qx qy).2 * (rot2D n kx ky).2 := by
  unfold rot2D
  dsimp only
  have h1 : (m + shift) - (n + shift) = m - n := by ring
  have hcos : Real.cos (m + shift) * Real.cos (n + shift) +
      Real.sin (m + shift) * Real.sin (n + shift) =
      Real.cos m * Real.cos n + Real.sin m * Real.sin n := by
    rw [← Real.cos_sub, ← Real.cos_sub, h1]
  have hsin : Real.sin (m + shift) * Real.cos (n + shift) -
      Real.cos (m + shift) * Real.sin (n + shift) =
      Real.sin m * Real.cos n - Real.cos m * Real.sin n := by
    rw [← Real.sin_sub, ← Real.sin_sub, h1]
  calc (qx * Real.cos (m + shift) - qy * Real.sin (m + shift)) *
        (kx * Real.cos (n + shift) - ky * Real.sin (n + shift)) +
        (qx * Real.sin (m + shift) + qy * Real.cos (m + shift)) *
        (kx * Real.sin (n + shift) + ky * Real.cos (n + shift))
      = (qx * kx + qy * ky) * (Real.cos (m + shift) * Real.cos (n + shift) +
          Real.sin (m + shift) * Real.sin (n + shift)) +
        (qx * ky - qy * kx) * (Real.sin (m + shift) * Real.cos (n + shift) -
          Real.cos (m + shift) * Real.sin (n + shift)) := by ring
    _ = (qx * kx + qy * ky) * (Real.cos m * Real.cos n + Real.sin m * Real.sin n) +
        (qx * ky - qy * kx) * (Real.sin m * Real.cos n - Real.cos m * Real.sin n) := by
          rw [hcos, hsin]
    _ = (qx * Real.cos m - qy * Real.sin m) * (kx * Real.cos n - ky * Real.sin n) +
        (qx * Real.sin m + qy * Real.cos m) * (kx * Real.sin n + ky * Real.cos n) := by ring

theorem rot2D_det_one (theta : ℝ) :
    Real.cos theta * Real.cos theta - (-Real.sin theta) * Real.sin theta = 1 := by
  have hsc := Real.sin_sq_add_cos_sq theta
  linarith [show Real.cos theta * Real.cos theta - (-Real.sin theta) * Real.sin theta =
    Real.sin theta ^ 2 + Real.cos theta ^ 2 by ring]

end Stratum.Universal.RotaryEmbeddingInvariance
