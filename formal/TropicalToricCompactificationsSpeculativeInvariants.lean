import Mathlib

/-!
  # Formal Verification of TropicalToricCompactificationsSpeculativeInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of compactified speculative-decoding trees:
  node-count capacity bounds, boundary-pruning contraction, idempotence of
  compactification pruning, and exact base-depth recovery.
-/

namespace Stratum.Universal.TropicalToricCompactificationsSpeculativeInvariants

/-- Compactified speculative tree tracking interior depth and boundary nodes. -/
@[ext]
structure CompactSpecTree where
  baseDepth : ℕ
  boundaryNodes : ℕ
  maxBoundary : ℕ
  h_b : boundaryNodes ≤ maxBoundary

/-- Total nodes in the compactified speculative tree. -/
def compactifiedNodes (t : CompactSpecTree) : ℕ :=
  t.baseDepth + t.boundaryNodes

/-- Upper-bound capacity of the compactified tree. -/
def compactifiedCap (t : CompactSpecTree) : ℕ :=
  t.baseDepth + t.maxBoundary

/-- Prune all boundary nodes from the compactified tree. -/
def compactifyPrune (t : CompactSpecTree) : CompactSpecTree where
  baseDepth := t.baseDepth
  boundaryNodes := 0
  maxBoundary := t.maxBoundary
  h_b := Nat.zero_le t.maxBoundary

/-- Total compactified node count never exceeds `compactifiedCap t`. -/
theorem compactifiedNodes_le_cap (t : CompactSpecTree) :
    compactifiedNodes t ≤ compactifiedCap t :=
  Nat.add_le_add_left t.h_b t.baseDepth

/-- Boundary pruning never increases total speculative tree nodes. -/
theorem compactifyPrune_le (t : CompactSpecTree) :
    compactifiedNodes (compactifyPrune t) ≤ compactifiedNodes t := by
  unfold compactifiedNodes compactifyPrune
  dsimp only
  omega

/-- Boundary pruning is idempotent. -/
theorem compactifyPrune_idempotent (t : CompactSpecTree) :
    compactifyPrune (compactifyPrune t) = compactifyPrune t := by
  unfold compactifyPrune
  ext <;> rfl

/-- Boundary pruning reduces total node count to exact `t.baseDepth`. -/
theorem compactifyPrune_exact_base (t : CompactSpecTree) :
    compactifiedNodes (compactifyPrune t) = t.baseDepth := by
  unfold compactifiedNodes compactifyPrune
  simp

end Stratum.Universal.TropicalToricCompactificationsSpeculativeInvariants
