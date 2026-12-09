import Mathlib

/-!
  # Formal Verification of SpeculativeBranchMergingInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Speculative decoding tree-branch merging (Medusa / SpecInfer):
  prefix-tree union deduplication `|A ∪ B| ≤ |A| + |B|`,
  shared-prefix KV-cache memory savings, and associative branch-score aggregation.
-/

namespace Stratum.Universal.SpeculativeBranchMergingInvariants

theorem branch_deduplication_saves_nodes {α : Type*} [DecidableEq α] (A B : Finset α) :
    (A ∪ B).card ≤ A.card + B.card :=
  Finset.card_union_le A B

theorem shared_prefix_savings_exact {α : Type*} [DecidableEq α] (A B : Finset α) :
    (A ∪ B).card + (A ∩ B).card = A.card + B.card :=
  Finset.card_union_add_card_inter A B

theorem merged_logprob_sum_assoc (a b c : ℝ) :
    (a + b) + c = a + (b + c) :=
  add_assoc a b c

theorem merged_branch_max_monotone {s1 s2 m : ℝ} (h : s1 ≤ s2) :
    max s1 m ≤ max s2 m :=
  max_le_max_right m h

end Stratum.Universal.SpeculativeBranchMergingInvariants
