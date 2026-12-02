import Mathlib

/-!
  # Formal Verification of AdicHuberInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of Huber adic-ring valuations:
  ultrametric strong triangle inequality, additive commutativity, two-layer
  residual ultrametric bounds, and power-boundedness stability `|a| ≤ 1 → |a^k| ≤ 1`.
-/

namespace Stratum.Universal.AdicHuberInvariants

/-- Multiplicative ultrametric Huber valuation on `ℤ`. -/
structure HuberRingValuation where
  v : ℤ → ℝ
  h_nonneg : ∀ x, 0 ≤ v x
  h_one : v 1 = 1
  h_ultra : ∀ x y, v (x + y) ≤ max (v x) (v y)
  h_mul : ∀ x y, v (x * y) = v x * v y

/-- Strong ultrametric triangle inequality `v(x + y) ≤ max (v x) (v y)`. -/
theorem ultrametric_strong_triangle (H : HuberRingValuation) (x y : ℤ) :
    H.v (x + y) ≤ max (H.v x) (H.v y) :=
  H.h_ultra x y

/-- Valuation invariance under additive commutativity `v(x + y) = v(y + x)`. -/
theorem ultrametric_add_comm (H : HuberRingValuation) (x y : ℤ) :
    H.v (x + y) = H.v (y + x) := by
  rw [add_comm]

/-- Two-layer residual perturbation stays bounded by the maximum of signal and residuals. -/
theorem two_layer_residual_bounded (H : HuberRingValuation) (x e₁ e₂ : ℤ) :
    H.v (x + e₁ + e₂) ≤ max (H.v x) (max (H.v e₁) (H.v e₂)) := by
  calc
    H.v (x + e₁ + e₂) ≤ max (H.v (x + e₁)) (H.v e₂) := H.h_ultra (x + e₁) e₂
    _ ≤ max (max (H.v x) (H.v e₁)) (H.v e₂) := max_le_max_right _ (H.h_ultra x e₁)
    _ = max (H.v x) (max (H.v e₁) (H.v e₂)) := max_assoc _ _ _

/-- Power-bounded elements (`v(a) ≤ 1`) remain bounded by `1` for all powers `a^k`. -/
theorem power_bounded_stable (H : HuberRingValuation) (a : ℤ) (ha : H.v a ≤ 1) (k : ℕ) :
    H.v (a ^ k) ≤ 1 := by
  induction k with
  | zero =>
    simp [H.h_one]
  | succ k ih =>
    rw [pow_succ, H.h_mul]
    exact mul_le_one₀ ih (H.h_nonneg a) ha

end Stratum.Universal.AdicHuberInvariants
