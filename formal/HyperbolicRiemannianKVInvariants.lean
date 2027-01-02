import Mathlib

/-!
  # Formal Verification of HyperbolicRiemannianKVInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of hyperbolic Poincaré-disk and Lorentzian
  KV-cache geometry: conformal metric factor positivity (`≥ 2`), Lorentz
  bilinear form symmetry, and exact isometry invariance under hyperbolic boosts.
-/

namespace Stratum.Universal.HyperbolicRiemannianKVInvariants

/-- Point `(x, y)` inside the open unit Poincaré disk `x² + y² < 1`. -/
structure PoincareDiskPoint where
  x : ℝ
  y : ℝ
  h_disk : x ^ 2 + y ^ 2 < 1

/-- Poincaré disk conformal metric factor `λ(p) = 2 / (1 - ‖p‖²)`. -/
noncomputable def poincareConformalFactor (p : PoincareDiskPoint) : ℝ :=
  2 / (1 - (p.x ^ 2 + p.y ^ 2))

/-- 2D Minkowski / Lorentz bilinear form `u₀ v₀ - u₁ v₁`. -/
def lorentzInner (u₀ u₁ v₀ v₁ : ℝ) : ℝ :=
  u₀ * v₀ - u₁ * v₁

/-- The Poincaré conformal factor is strictly positive everywhere in the disk. -/
theorem poincareConformalFactor_pos (p : PoincareDiskPoint) :
    0 < poincareConformalFactor p := by
  unfold poincareConformalFactor
  have h_den : 0 < 1 - (p.x ^ 2 + p.y ^ 2) := sub_pos.mpr p.h_disk
  exact div_pos (by norm_num) h_den

/-- The Poincaré conformal factor is at least `2` everywhere in the disk. -/
theorem poincareConformalFactor_ge_two (p : PoincareDiskPoint) :
    2 ≤ poincareConformalFactor p := by
  unfold poincareConformalFactor
  have h_den_pos : 0 < 1 - (p.x ^ 2 + p.y ^ 2) := sub_pos.mpr p.h_disk
  have h_den_le : 1 - (p.x ^ 2 + p.y ^ 2) ≤ 1 := by
    linarith [sq_nonneg p.x, sq_nonneg p.y]
  rw [le_div_iff₀ h_den_pos]
  linarith

/-- The Lorentzian bilinear form is symmetric. -/
theorem lorentzInner_symm (u₀ u₁ v₀ v₁ : ℝ) :
    lorentzInner u₀ u₁ v₀ v₁ = lorentzInner v₀ v₁ u₀ u₁ := by
  unfold lorentzInner
  ring

/-- Hyperbolic Lorentz boosts (`c² - s² = 1`) preserve the Lorentzian inner product exactly. -/
theorem lorentzBoost_preserves_form (c s u₀ u₁ v₀ v₁ : ℝ) (h_hyp : c ^ 2 - s ^ 2 = 1) :
    lorentzInner (c * u₀ + s * u₁) (s * u₀ + c * u₁)
      (c * v₀ + s * v₁) (s * v₀ + c * v₁) = lorentzInner u₀ u₁ v₀ v₁ := by
  unfold lorentzInner
  have h_eq : (c * u₀ + s * u₁) * (c * v₀ + s * v₁) - (s * u₀ + c * u₁) * (s * v₀ + c * v₁) =
      (c ^ 2 - s ^ 2) * (u₀ * v₀ - u₁ * v₁) := by
    ring
  rw [h_eq, h_hyp, one_mul]

end Stratum.Universal.HyperbolicRiemannianKVInvariants
