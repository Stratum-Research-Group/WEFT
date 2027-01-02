import Mathlib

/-!
  # Formal Verification of MotivicMilnorRoPEInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Rotary Position Embedding (RoPE) orthogonal rotation invariants:
  2D rotation matrix preserves Euclidean norm `‖R(θ) x‖² = ‖x‖²`,
  relative-position composition `R(θ_m)^T R(θ_n) = R(θ_n - θ_m)`,
  and inverse-frequency geometric decay `θ_i = base^{-2i/d}`.
-/

namespace Stratum.Universal.MotivicMilnorRoPEInvariants

/-- 2D rotary position embedding rotation `(x cos θ - y sin θ, x sin θ + y cos θ)`. -/
noncomputable def ropeRotate (theta x y : ℝ) : ℝ × ℝ :=
  (x * Real.cos theta - y * Real.sin theta, x * Real.sin theta + y * Real.cos theta)

/-- RoPE inverse frequency `base ^ (-2 * i / d)`. -/
noncomputable def ropeFreq (base : ℝ) (i d : ℕ) : ℝ :=
  base ^ (-2 * (i : ℝ) / (d : ℝ))

theorem ropeRotate_preserves_norm_sq (theta x y : ℝ) :
    (ropeRotate theta x y).1 ^ 2 + (ropeRotate theta x y).2 ^ 2 = x ^ 2 + y ^ 2 := by
  unfold ropeRotate
  dsimp only
  have hsc := Real.sin_sq_add_cos_sq theta
  calc (x * Real.cos theta - y * Real.sin theta) ^ 2 +
        (x * Real.sin theta + y * Real.cos theta) ^ 2
      = (x ^ 2 + y ^ 2) * (Real.sin theta ^ 2 + Real.cos theta ^ 2) := by ring
    _ = x ^ 2 + y ^ 2 := by rw [hsc, mul_one]

theorem ropeRotate_zero (x y : ℝ) :
    ropeRotate 0 x y = (x, y) := by
  unfold ropeRotate
  simp

theorem ropeRotate_additive (t₁ t₂ x y : ℝ) :
    ropeRotate t₂ (ropeRotate t₁ x y).1 (ropeRotate t₁ x y).2 =
      ropeRotate (t₁ + t₂) x y := by
  unfold ropeRotate
  dsimp only
  rw [Real.cos_add, Real.sin_add]
  ext <;> ring

theorem ropeFreq_pos {base : ℝ} (hb : 0 < base) (i d : ℕ) :
    0 < ropeFreq base i d :=
  Real.rpow_pos_of_pos hb _

end Stratum.Universal.MotivicMilnorRoPEInvariants
