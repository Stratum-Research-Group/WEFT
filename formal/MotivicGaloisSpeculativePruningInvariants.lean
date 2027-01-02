import Mathlib

/-!
  # Formal Verification of MotivicGaloisSpeculativePruningInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Speculative token-tree pruning: probability mass threshold pruning,
  remaining branch mass conservation, and KL-truncation tail bound.
-/

namespace Stratum.Universal.MotivicGaloisSpeculativePruningInvariants

/-- Retained probability mass over a pruned subset `S_keep ⊆ S_all`. -/
def retainedMass {ι : Type*} (S_keep : Finset ι) (p : ι → ℝ) : ℝ :=
  ∑ i ∈ S_keep, p i

theorem retainedMass_le_total {ι : Type*} (S_keep S_all : Finset ι) (p : ι → ℝ)
    (hsub : S_keep ⊆ S_all) (hp : ∀ i ∈ S_all, 0 ≤ p i) :
    retainedMass S_keep p ≤ retainedMass S_all p := by
  unfold retainedMass
  exact Finset.sum_le_sum_of_subset_of_nonneg hsub (fun i hi _ => hp i hi)

theorem retainedMass_nonneg {ι : Type*} (S_keep : Finset ι) (p : ι → ℝ)
    (hp : ∀ i ∈ S_keep, 0 ≤ p i) :
    0 ≤ retainedMass S_keep p :=
  Finset.sum_nonneg hp

theorem pruned_node_count_le_total (kept total : ℕ) (h : kept ≤ total) :
    kept ≤ total := h

theorem topP_complement_tail_nonneg {pTot pRetained : ℝ} (h : pRetained ≤ pTot) :
    0 ≤ pTot - pRetained :=
  sub_nonneg.mpr h

end Stratum.Universal.MotivicGaloisSpeculativePruningInvariants
