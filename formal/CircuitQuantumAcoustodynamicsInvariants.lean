-- WEFT:PROTECTED (hand-written; auto_upgrade must not overwrite)
import Mathlib

/-! Giant-atom decay Γ = 4γ₀ sin²(φ/2) is bounded in [0, 4γ₀]. -/
namespace Weft.GiantAtom

noncomputable def decay (γ φ : ℝ) : ℝ := 4 * γ * Real.sin (φ / 2) ^ 2

theorem decay_nonneg (γ φ : ℝ) (hγ : 0 ≤ γ) : 0 ≤ decay γ φ := by
  unfold decay; positivity

theorem decay_le (γ φ : ℝ) (hγ : 0 ≤ γ) : decay γ φ ≤ 4 * γ := by
  unfold decay
  have : Real.sin (φ / 2) ^ 2 ≤ 1 := by nlinarith [Real.sin_sq_add_cos_sq (φ / 2), sq_nonneg (Real.cos (φ / 2))]
  nlinarith

theorem decay_periodic (γ φ : ℝ) : decay γ (φ + 2 * Real.pi) = decay γ φ := by
  unfold decay
  have : Real.sin ((φ + 2 * Real.pi) / 2) = -Real.sin (φ / 2) := by
    rw [show (φ + 2 * Real.pi) / 2 = φ / 2 + Real.pi by ring, Real.sin_add_pi]
  rw [this]; ring

end Weft.GiantAtom
