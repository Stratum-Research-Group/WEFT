import Mathlib

/-!
  # Formal Verification of TropicalWronskianPruningInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of classical and tropical Wronskian pruning:
  antisymmetry of the 2×2 Wronskian determinant, exact vanishing on collinear
  (redundant) KV heads, self-annihilation, and tropical Wronskian shift invariance.
-/

namespace Stratum.Universal.TropicalWronskianPruningInvariants

/-- Classical 2×2 Wronskian determinant `u₀ v₁ - u₁ v₀`. -/
def wronskian2 (u₀ u₁ v₀ v₁ : ℝ) : ℝ :=
  u₀ * v₁ - u₁ * v₀

/-- Tropical 2×2 Wronskian permanent `max (u₀ + v₁) (u₁ + v₀)`. -/
def tropWronskian2 (u₀ u₁ v₀ v₁ : ℝ) : ℝ :=
  max (u₀ + v₁) (u₁ + v₀)

/-- The 2×2 Wronskian is antisymmetric under column swap. -/
theorem wronskian2_antisymm (u₀ u₁ v₀ v₁ : ℝ) :
    wronskian2 u₀ u₁ v₀ v₁ = -wronskian2 v₀ v₁ u₀ u₁ := by
  unfold wronskian2
  ring

/-- Collinear (linearly dependent) KV heads `(u₀, u₁)` and `(c u₀, c u₁)` have zero Wronskian. -/
theorem wronskian2_collinear_zero (u₀ u₁ c : ℝ) :
    wronskian2 u₀ u₁ (c * u₀) (c * u₁) = 0 := by
  unfold wronskian2
  ring

/-- The Wronskian of any vector with itself vanishes identically. -/
theorem wronskian2_self_zero (u₀ u₁ : ℝ) :
    wronskian2 u₀ u₁ u₀ u₁ = 0 := by
  unfold wronskian2
  ring

/-- Shifting the first head by constant `c` shifts the tropical Wronskian by `c`. -/
theorem tropWronskian2_shift_invariant (u₀ u₁ v₀ v₁ c : ℝ) :
    tropWronskian2 (u₀ + c) (u₁ + c) v₀ v₁ = tropWronskian2 u₀ u₁ v₀ v₁ + c := by
  unfold tropWronskian2
  have h1 : u₀ + c + v₁ = (u₀ + v₁) + c := by ring
  have h2 : u₁ + c + v₀ = (u₁ + v₀) + c := by ring
  rw [h1, h2, max_add]

end Stratum.Universal.TropicalWronskianPruningInvariants
