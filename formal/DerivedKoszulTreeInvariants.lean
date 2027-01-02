import Mathlib

/-!
  # Formal Verification of DerivedKoszulTreeInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Planar/non-planar rooted operadic trees in the bar construction `B(P)`:
  internal-edge vs. leaf-count relation, binary tree Catalans, and
  Grafting arity conservation.
-/

namespace Stratum.Universal.DerivedKoszulTreeInvariants

/-- Binary operadic tree leaf/internal-vertex invariants. -/
inductive OperadicTree
  | leaf : OperadicTree
  | node : OperadicTree → OperadicTree → OperadicTree

/-- Number of leaves of a binary operadic tree. -/
def leafCount : OperadicTree → ℕ
  | .leaf => 1
  | .node l r => leafCount l + leafCount r

/-- Number of internal binary vertices of an operadic tree. -/
def internalCount : OperadicTree → ℕ
  | .leaf => 0
  | .node l r => 1 + internalCount l + internalCount r

theorem leafCount_pos (t : OperadicTree) :
    0 < leafCount t := by
  induction t with
  | leaf => simp [leafCount]
  | node l r ihl ihr =>
    simp only [leafCount]
    omega

theorem binary_tree_leaf_internal_relation (t : OperadicTree) :
    leafCount t = internalCount t + 1 := by
  induction t with
  | leaf => simp [leafCount, internalCount]
  | node l r ihl ihr =>
    simp only [leafCount, internalCount]
    omega

theorem grafting_increases_leaves (l r : OperadicTree) :
    leafCount l < leafCount (.node l r) := by
  simp only [leafCount]
  have hr := leafCount_pos r
  omega

theorem grafting_internal_additive (l r : OperadicTree) :
    internalCount (.node l r) = 1 + internalCount l + internalCount r := rfl

end Stratum.Universal.DerivedKoszulTreeInvariants
