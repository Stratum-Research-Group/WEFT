import Mathlib

/-!
  # Formal Verification of MasterCouncilConsensusInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Byzantine-tolerant master council consensus:
  quorum intersection `2 * q > N + f`, supermajority threshold `3f + 1 ≤ N`,
  and weighted voting convex hull invariance.
-/

namespace Stratum.Universal.MasterCouncilConsensusInvariants

/-- BFT council parameters with `N` replicas, at most `f` Byzantine faults, and `3f + 1 ≤ N`. -/
structure BFTCouncil where
  totalNodes : ℕ
  maxFaults : ℕ
  bft_bound : 3 * maxFaults + 1 ≤ totalNodes

/-- Quorum size `N - f` (equivalently `2f + 1` when `N = 3f + 1`). -/
def quorumSize (c : BFTCouncil) : ℕ :=
  c.totalNodes - c.maxFaults

theorem two_quorums_intersect_at_honest_node (c : BFTCouncil) :
    c.totalNodes + c.maxFaults < 2 * quorumSize c := by
  unfold quorumSize
  have hb := c.bft_bound
  omega

theorem quorumSize_pos (c : BFTCouncil) :
    0 < quorumSize c := by
  unfold quorumSize
  have hb := c.bft_bound
  omega

theorem weighted_vote_bounded {ι : Type*} (S : Finset ι) (w v : ι → ℝ)
    (hw : ∀ i ∈ S, 0 ≤ w i) (hsum : ∑ i ∈ S, w i = 1)
    {M : ℝ} (hv : ∀ i ∈ S, v i ≤ M) :
    ∑ i ∈ S, w i * v i ≤ M := by
  calc ∑ i ∈ S, w i * v i
      ≤ ∑ i ∈ S, w i * M :=
        Finset.sum_le_sum (fun i hi => mul_le_mul_of_nonneg_left (hv i hi) (hw i hi))
    _ = (∑ i ∈ S, w i) * M := (Finset.sum_mul S w M).symm
    _ = M := by rw [hsum, one_mul]

theorem zero_faults_single_node_quorum :
    quorumSize ⟨1, 0, by norm_num⟩ = 1 := by
  unfold quorumSize
  simp

end Stratum.Universal.MasterCouncilConsensusInvariants
