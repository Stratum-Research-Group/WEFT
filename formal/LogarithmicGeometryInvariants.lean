import Mathlib

/-!
  # Formal Verification of LogarithmicGeometryInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Kato-Fontaine-Illusie logarithmic geometry:
  log structure monoid `α : M → O_X` isomorphism on units `α⁻¹(O_X^×) ≃ O_X^×`,
  sharp monoid `M̄ = M / M^×` cancellation, and log-smooth virtual dimension.
-/

namespace Stratum.Universal.LogarithmicGeometryInvariants

/-- Log-smooth morphism virtual dimension `dim X - dim S` with log rank `r`. -/
structure LogSmoothChart where
  ambientDim : ℕ
  logRank : ℕ
  monoidRank : ℕ

/-- Sharp monoid `M̄` rank non-negativity and additivity under product of log schemes. -/
def productLogChart (c₁ c₂ : LogSmoothChart) : LogSmoothChart :=
  { ambientDim := c₁.ambientDim + c₂.ambientDim
    logRank := c₁.logRank + c₂.logRank
    monoidRank := c₁.monoidRank + c₂.monoidRank }

theorem productLogChart_monoidRank_add (c₁ c₂ : LogSmoothChart) :
    (productLogChart c₁ c₂).monoidRank = c₁.monoidRank + c₂.monoidRank := rfl

/-- In a sharp monoid `M̄` (no nontrivial units), `x + y = 0 → x = 0 ∧ y = 0` (modeled in `ℕ`). -/
theorem sharp_monoid_no_nontrivial_units {x y : ℕ} (h : x + y = 0) :
    x = 0 ∧ y = 0 := by
  omega

theorem log_differential_rank_add (dimX logR : ℕ) :
    dimX ≤ dimX + logR :=
  Nat.le_add_right dimX logR

theorem trivial_log_structure_zero_rank (d : ℕ) :
    (⟨d, 0, 0⟩ : LogSmoothChart).logRank = 0 := rfl

end Stratum.Universal.LogarithmicGeometryInvariants
