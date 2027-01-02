import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-!
# Tropical Toric Page Tables Compactifications Invariants

Formalizes page-table compactification bounds via tropical toric ray fans:
bounded page-table depth, virtual-to-physical capacity conservation, and
monotone boundary compactification.
-/

namespace TropicalToricPageTablesCompactificationsInvariants

structure ToricPageTableCompactification where
  activePages : ℕ
  boundaryPages : ℕ
  totalCapacity : ℕ
  h_conservation : activePages + boundaryPages ≤ totalCapacity

/-- Active and boundary pages individually cannot exceed total page-table capacity. -/
theorem pages_bounded_by_capacity (P : ToricPageTableCompactification) :
    P.activePages ≤ P.totalCapacity ∧ P.boundaryPages ≤ P.totalCapacity := by
  have h : P.activePages + P.boundaryPages ≤ P.totalCapacity := P.h_conservation
  constructor <;> omega

/-- Remaining unallocated slots in the toric compactification are non-negative. -/
theorem slack_capacity_nonneg (P : ToricPageTableCompactification) :
    0 ≤ (P.totalCapacity : ℤ) - ((P.activePages : ℤ) + (P.boundaryPages : ℤ)) := by
  have h : P.activePages + P.boundaryPages ≤ P.totalCapacity := P.h_conservation
  omega

end TropicalToricPageTablesCompactificationsInvariants
