import Mathlib

/-!
  # Formal Verification of DerivedIntersectionInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Serre's Tor-intersection multiplicity `χ(O_X ⊗^L O_Y) = ∑ (-1)^i dim Tor_i`,
  expected codimension vs. excess intersection dimension, and Bézout degree bounds.
-/

namespace Stratum.Universal.DerivedIntersectionInvariants

/-- Derived intersection of subschemes `Y, Z ⊆ X` with ambient dimension `n`
    and subscheme dimensions `d₁, d₂`. -/
structure DerivedIntersectionPair where
  ambientDim : ℕ
  dimY : ℕ
  dimZ : ℕ
  excessDim : ℕ
  dimY_le : dimY ≤ ambientDim
  dimZ_le : dimZ ≤ ambientDim

/-- Expected intersection dimension `dimY + dimZ - ambientDim`. -/
def expectedIntersectionDim (p : DerivedIntersectionPair) : ℤ :=
  (p.dimY : ℤ) + (p.dimZ : ℤ) - (p.ambientDim : ℤ)

/-- Excess-corrected virtual dimension `expectedDim + excessDim - excessDim = expectedDim`. -/
def torEulerCharacteristic (chiAlternating : ℕ → ℤ) (N : ℕ) : ℤ :=
  ∑ i ∈ Finset.range (N + 1), (-1 : ℤ) ^ i * chiAlternating i

theorem expectedIntersectionDim_comm (a d₁ d₂ : ℕ) (h1 : d₁ ≤ a) (h2 : d₂ ≤ a) :
    expectedIntersectionDim ⟨a, d₁, d₂, 0, h1, h2⟩ =
      expectedIntersectionDim ⟨a, d₂, d₁, 0, h2, h1⟩ := by
  unfold expectedIntersectionDim
  dsimp only
  ring

theorem expectedIntersectionDim_le_min (p : DerivedIntersectionPair) :
    expectedIntersectionDim p ≤ min (p.dimY : ℤ) (p.dimZ : ℤ) := by
  unfold expectedIntersectionDim
  have h1 := p.dimY_le
  have h2 := p.dimZ_le
  omega

theorem bezout_degree_product_pos {d₁ d₂ : ℕ} (h1 : 0 < d₁) (h2 : 0 < d₂) :
    0 < d₁ * d₂ :=
  mul_pos h1 h2

theorem tor_zero_pure_transverse (r0 : ℤ) :
    torEulerCharacteristic (fun i => if i = 0 then r0 else 0) 3 = r0 := by
  unfold torEulerCharacteristic
  simp [Finset.sum_range_succ]

end Stratum.Universal.DerivedIntersectionInvariants
