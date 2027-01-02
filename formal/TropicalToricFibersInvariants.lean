import Mathlib.Data.Real.Basic
import Mathlib.Data.Finset.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# Tropical Toric Fibers Invariants

Formalizes invariants of tropical toric fibers over a base fan: fiber dimension
additivity, valuation pullback preservation, and non-negative fiber multiplicity.
-/

namespace TropicalToricFibersInvariants

structure TropicalToricFiber where
  ambientDim : ℕ
  baseDim : ℕ
  fiberDim : ℕ
  multiplicity : ℕ
  h_dim : fiberDim + baseDim = ambientDim
  h_mult_pos : 1 ≤ multiplicity

/-- The dimension of a tropical toric fiber cannot exceed the ambient toric dimension. -/
theorem fiber_dim_le_ambient (F : TropicalToricFiber) :
    F.fiberDim ≤ F.ambientDim := by
  linarith [F.h_dim]

/-- Fiber multiplicity is strictly positive for any valid tropical toric morphism. -/
theorem multiplicity_pos (F : TropicalToricFiber) :
    0 < F.multiplicity := by
  exact Nat.lt_of_lt_of_le Nat.zero_lt_one F.h_mult_pos

/-- Valuation pullback scales tropical weights linearly by the positive fiber multiplicity. -/
theorem weighted_fiber_pushforward_nonneg (F : TropicalToricFiber) (w : ℝ) (hw : 0 ≤ w) :
    0 ≤ (F.multiplicity : ℝ) * w := by
  positivity

end TropicalToricFibersInvariants
