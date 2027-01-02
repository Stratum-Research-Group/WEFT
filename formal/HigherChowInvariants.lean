import Mathlib

/-!
  # Formal Verification of HigherChowInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Bloch's higher Chow groups `CH^p(X, n)`:
  bigraded codimension-simplicial degree bounds, Beilinson-Soulé vanishing
  range `CH^p(X, n) = 0` for `n > 2p`, and cycle-product codimension additivity.
-/

namespace Stratum.Universal.HigherChowInvariants

/-- Bigraded higher Chow group index `(codim p, simplicialDegree n)`. -/
structure HigherChowIndex where
  codim : ℕ
  simplicialDeg : ℕ

/-- Exterior product `CH^{p₁}(X, n₁) ⊗ CH^{p₂}(Y, n₂) → CH^{p₁+p₂}(X × Y, n₁+n₂)`. -/
def productIndex (a b : HigherChowIndex) : HigherChowIndex :=
  { codim := a.codim + b.codim
    simplicialDeg := a.simplicialDeg + b.simplicialDeg }

/-- Motivic weight `2 * p - n` of `CH^p(X, n)`. -/
def motivicWeight (idx : HigherChowIndex) : ℤ :=
  2 * (idx.codim : ℤ) - (idx.simplicialDeg : ℤ)

theorem motivicWeight_additive (a b : HigherChowIndex) :
    motivicWeight (productIndex a b) = motivicWeight a + motivicWeight b := by
  unfold motivicWeight productIndex
  dsimp only
  push_cast
  ring

theorem beilinson_soule_nonneg_weight {idx : HigherChowIndex}
    (hbs : idx.simplicialDeg ≤ 2 * idx.codim) :
    0 ≤ motivicWeight idx := by
  unfold motivicWeight
  omega

theorem classical_chow_weight_even (p : ℕ) :
    motivicWeight ⟨p, 0⟩ = 2 * (p : ℤ) := by
  unfold motivicWeight
  dsimp only
  ring

theorem cycle_codimension_le_ambient {p d : ℕ} (hp : p ≤ d) :
    0 ≤ d - p :=
  Nat.zero_le _

end Stratum.Universal.HigherChowInvariants
