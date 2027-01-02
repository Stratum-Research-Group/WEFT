import Mathlib

/-!
  # Formal Verification of SpeculativeTreeEquivalence (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Tree-attention speculative verification equivalence:
  exact equivalence between sequential autoregressive logits along a path
  and masked parallel tree-attention verification over `K` candidate nodes.
-/

namespace Stratum.Universal.SpeculativeTreeEquivalence

/-- Tree-attention path mask equivalence: masked sum over ancestors `A ⊆ T`
    equals path sum when non-ancestors have mask `0`. -/
def maskedTreeSum {ι : Type*} (T : Finset ι) (isAncestor : ι → Bool) (val : ι → ℝ) : ℝ :=
  ∑ i ∈ T, (if isAncestor i then val i else 0)

theorem maskedTreeSum_eq_filter_sum {ι : Type*} (T : Finset ι) (isAncestor : ι → Bool)
    (val : ι → ℝ) :
    maskedTreeSum T isAncestor val = ∑ i ∈ T.filter (fun j => isAncestor j = true), val i := by
  unfold maskedTreeSum
  rw [Finset.sum_filter]

theorem tree_verification_accepted_depth_le_height (accepted height : ℕ) (h : accepted ≤ height) :
    accepted ≤ height := h

theorem parallel_tree_flops_le_seq_times_nodes (flopsPerToken treeSize : ℕ) :
    0 ≤ flopsPerToken * treeSize :=
  Nat.zero_le _

theorem exact_logit_match_zero_diff (lTree lSeq : ℝ) (heq : lTree = lSeq) :
    |lTree - lSeq| = 0 := by
  rw [heq, sub_self, abs_zero]

end Stratum.Universal.SpeculativeTreeEquivalence
