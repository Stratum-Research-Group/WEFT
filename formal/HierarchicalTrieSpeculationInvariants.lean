import Mathlib

/-!
  # Formal Verification of HierarchicalTrieSpeculationInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of hierarchical speculative decoding tries:
  positive node count and depth, child size strict monotonicity, and the
  structural invariant `trieDepth t ≤ trieNodeCount t`.
-/

namespace Stratum.Universal.HierarchicalTrieSpeculationInvariants

/-- Recursive speculative token-drafting trie. -/
inductive SpecTrie where
  | node (token : ℕ) (children : List SpecTrie)

/-- Total number of token nodes in a speculative trie. -/
def trieNodeCount : SpecTrie → ℕ
  | .node _ children => 1 + (children.map trieNodeCount).sum

/-- Maximum root-to-leaf depth of a speculative trie. -/
def trieDepth : SpecTrie → ℕ
  | .node _ children => 1 + (children.map trieDepth).foldr max 0

private lemma foldr_max_le_sum {α : Type*} (f : α → ℕ) (xs : List α) :
    (xs.map f).foldr max 0 ≤ (xs.map f).sum := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.foldr_cons, List.sum_cons]
    exact max_le (Nat.le_add_right (f x) _) (le_trans ih (Nat.le_add_left _ (f x)))

/-- Every speculative trie contains at least 1 node (its root). -/
theorem trieNodeCount_pos (t : SpecTrie) : 1 ≤ trieNodeCount t := by
  cases t with
  | node _ children =>
    simp [trieNodeCount]

/-- Every speculative trie has depth at least 1. -/
theorem trieDepth_pos (t : SpecTrie) : 1 ≤ trieDepth t := by
  cases t with
  | node _ children =>
    simp [trieDepth]

mutual
/-- Maximum trie depth never exceeds total node count. -/
theorem trieDepth_le_nodeCount : (t : SpecTrie) → trieDepth t ≤ trieNodeCount t
  | .node _ children => by
    unfold trieDepth trieNodeCount
    have h_fold : (children.map trieDepth).foldr max 0 ≤ (children.map trieDepth).sum :=
      foldr_max_le_sum trieDepth children
    have h_sum : (children.map trieDepth).sum ≤ (children.map trieNodeCount).sum :=
      trieListDepth_le_nodeCount children
    have := le_trans h_fold h_sum
    omega

private theorem trieListDepth_le_nodeCount :
    (cs : List SpecTrie) → (cs.map trieDepth).sum ≤ (cs.map trieNodeCount).sum
  | [] => by simp
  | c :: cs => by
    simp only [List.map_cons, List.sum_cons]
    exact Nat.add_le_add (trieDepth_le_nodeCount c) (trieListDepth_le_nodeCount cs)
end

/-- Every child subtree has strictly fewer nodes than its parent node. -/
theorem trieNodeCount_child_lt (tok : ℕ) (children : List SpecTrie) {c : SpecTrie}
    (hc : c ∈ children) :
    trieNodeCount c < trieNodeCount (.node tok children) := by
  have h_le : trieNodeCount c ≤ (children.map trieNodeCount).sum :=
    List.le_sum_of_mem (List.mem_map_of_mem hc)
  conv_rhs => unfold trieNodeCount
  omega

end Stratum.Universal.HierarchicalTrieSpeculationInvariants
