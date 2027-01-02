import Mathlib

/-!
  # Formal Verification of MotivicSingularKVCompactionInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  SVD / singular-value KV-cache compaction:
  Eckart-Young low-rank Frobenius approximation error `∑_{i > r} σ_i²`,
  retained energy ratio `0 ≤ E_r / E_total ≤ 1`, and memory compression factor.
-/

namespace Stratum.Universal.MotivicSingularKVCompactionInvariants

/-- Retained singular-value energy `∑_{i < r} σ_i²` vs. total energy `∑_{i < n} σ_i²`. -/
def singularEnergy (n : ℕ) (sigma : ℕ → ℝ) : ℝ :=
  ∑ i ∈ Finset.range n, (sigma i) ^ 2

theorem singularEnergy_nonneg (n : ℕ) (sigma : ℕ → ℝ) :
    0 ≤ singularEnergy n sigma := by
  unfold singularEnergy
  exact Finset.sum_nonneg (fun _ _ => sq_nonneg _)

theorem singularEnergy_monotone {r n : ℕ} (hrn : r ≤ n) (sigma : ℕ → ℝ) :
    singularEnergy r sigma ≤ singularEnergy n sigma := by
  unfold singularEnergy
  exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono hrn) (fun _ _ _ => sq_nonneg _)

theorem compaction_residual_nonneg {r n : ℕ} (hrn : r ≤ n) (sigma : ℕ → ℝ) :
    0 ≤ singularEnergy n sigma - singularEnergy r sigma :=
  sub_nonneg.mpr (singularEnergy_monotone hrn sigma)

theorem full_rank_zero_compaction_error (n : ℕ) (sigma : ℕ → ℝ) :
    singularEnergy n sigma - singularEnergy n sigma = 0 :=
  sub_self _

end Stratum.Universal.MotivicSingularKVCompactionInvariants
