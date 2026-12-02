import Mathlib

/-!
  # Formal Verification of TropicalModuliRoPEInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of Rotary Position Embeddings (RoPE):
  norm preservation, zero-angle identity, additive angle composition, and
  exact relative-position inner-product invariance `⟨R(mθ)q, R(nθ)k⟩ = ⟨R((m-n)θ)q, k⟩`.
-/

namespace Stratum.Universal.TropicalModuliRoPEInvariants

/-- 2D Rotary Position Embedding (RoPE) rotation by angle `θ`. -/
noncomputable def ropeRotate (θ x y : ℝ) : ℝ × ℝ :=
  (Real.cos θ * x - Real.sin θ * y, Real.sin θ * x + Real.cos θ * y)

/-- 2D Euclidean inner product. -/
def ropeDot (u v : ℝ × ℝ) : ℝ :=
  u.1 * v.1 + u.2 * v.2

/-- RoPE rotation preserves squared Euclidean norm `x² + y²` exactly. -/
theorem ropeRotate_preserves_normSq (θ x y : ℝ) :
    (ropeRotate θ x y).1 ^ 2 + (ropeRotate θ x y).2 ^ 2 = x ^ 2 + y ^ 2 := by
  unfold ropeRotate
  dsimp only
  have h_id := Real.cos_sq_add_sin_sq θ
  calc
    (Real.cos θ * x - Real.sin θ * y) ^ 2 + (Real.sin θ * x + Real.cos θ * y) ^ 2
        = (Real.cos θ ^ 2 + Real.sin θ ^ 2) * (x ^ 2 + y ^ 2) := by ring
    _ = 1 * (x ^ 2 + y ^ 2) := by rw [h_id]
    _ = x ^ 2 + y ^ 2 := one_mul _

/-- RoPE rotation at angle `0` is the exact identity. -/
theorem ropeRotate_zero (x y : ℝ) :
    ropeRotate 0 x y = (x, y) := by
  unfold ropeRotate
  simp

/-- RoPE rotations compose additively in angle: `R(θ₁ + θ₂) = R(θ₁) ∘ R(θ₂)`. -/
theorem ropeRotate_add (θ₁ θ₂ x y : ℝ) :
    ropeRotate (θ₁ + θ₂) x y =
      ropeRotate θ₁ (ropeRotate θ₂ x y).1 (ropeRotate θ₂ x y).2 := by
  unfold ropeRotate
  dsimp only
  rw [Real.cos_add, Real.sin_add]
  ext <;> dsimp only <;> ring

/-- Exact RoPE relative-position attention invariance:
    `⟨R(mθ) q, R(nθ) k⟩ = ⟨R((m - n)θ) q, k⟩`. -/
theorem rope_relative_position_invariance (m n θ : ℝ) (q k : ℝ × ℝ) :
    ropeDot (ropeRotate (m * θ) q.1 q.2) (ropeRotate (n * θ) k.1 k.2) =
      ropeDot (ropeRotate ((m - n) * θ) q.1 q.2) k := by
  unfold ropeDot ropeRotate
  dsimp only
  have h_sub : (m - n) * θ = m * θ - n * θ := by ring
  rw [h_sub, Real.cos_sub, Real.sin_sub]
  have h_id := Real.cos_sq_add_sin_sq (n * θ)
  have h_expand :
      (Real.cos (m * θ) * q.1 - Real.sin (m * θ) * q.2) *
          (Real.cos (n * θ) * k.1 - Real.sin (n * θ) * k.2) +
        (Real.sin (m * θ) * q.1 + Real.cos (m * θ) * q.2) *
          (Real.sin (n * θ) * k.1 + Real.cos (n * θ) * k.2) =
      ((Real.cos (m * θ) * Real.cos (n * θ) + Real.sin (m * θ) * Real.sin (n * θ)) * q.1 -
          (Real.sin (m * θ) * Real.cos (n * θ) - Real.cos (m * θ) * Real.sin (n * θ)) * q.2) * k.1 +
        ((Real.sin (m * θ) * Real.cos (n * θ) - Real.cos (m * θ) * Real.sin (n * θ)) * q.1 +
          (Real.cos (m * θ) * Real.cos (n * θ) + Real.sin (m * θ) * Real.sin (n * θ)) * q.2) * k.2 := by
    ring
  exact h_expand

end Stratum.Universal.TropicalModuliRoPEInvariants
