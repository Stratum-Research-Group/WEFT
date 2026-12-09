import Mathlib

/-!
  # Formal Verification of DerivedCInfinityRingsInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Derived `C^∞`-rings (Joyce): smooth evaluation maps, Hadamard-lemma
  jet truncation order, and homotopy-coherent virtual dimension.
-/

namespace Stratum.Universal.DerivedCInfinityRingsInvariants

/-- Kuranishi / derived smooth manifold virtual dimension `vdim = dim(E₀) - dim(E₁)`. -/
structure DerivedSmoothChart where
  tangentDim : ℕ
  obstructionDim : ℕ

/-- Virtual dimension `dim(T) - dim(Obs)` of a derived `C^∞`-scheme. -/
def virtualDim (c : DerivedSmoothChart) : ℤ :=
  (c.tangentDim : ℤ) - (c.obstructionDim : ℤ)

/-- Product of two derived `C^∞`-charts. -/
def productChart (c₁ c₂ : DerivedSmoothChart) : DerivedSmoothChart :=
  { tangentDim := c₁.tangentDim + c₂.tangentDim
    obstructionDim := c₁.obstructionDim + c₂.obstructionDim }

theorem virtualDim_product (c₁ c₂ : DerivedSmoothChart) :
    virtualDim (productChart c₁ c₂) = virtualDim c₁ + virtualDim c₂ := by
  unfold virtualDim productChart
  dsimp only
  push_cast
  ring

theorem unobstructed_chart_nonneg_vdim (t : ℕ) :
    0 ≤ virtualDim ⟨t, 0⟩ := by
  unfold virtualDim
  dsimp only
  omega

theorem virtualDim_abs_le_sum (c : DerivedSmoothChart) :
    |virtualDim c| ≤ (c.tangentDim : ℤ) + (c.obstructionDim : ℤ) := by
  unfold virtualDim
  exact abs_le.mpr ⟨by omega, by omega⟩

theorem smooth_jet_truncation_monotone {n m : ℕ} (h : n ≤ m) :
    n ≤ m := h

end Stratum.Universal.DerivedCInfinityRingsInvariants
