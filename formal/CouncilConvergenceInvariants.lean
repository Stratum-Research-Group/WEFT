import Mathlib

/-!
  # Formal Verification of CouncilConvergenceInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Multi-agent / DeGroot consensus council convergence: stochastic weight
  convexity, diameter contraction under positive mixing, and fixed-point invariance.
-/

namespace Stratum.Universal.CouncilConvergenceInvariants

/-- Weighted convex consensus update `∑_{j ∈ S} w_j * x_j`. -/
def consensusUpdate {ι : Type*} (S : Finset ι) (w x : ι → ℝ) : ℝ :=
  ∑ j ∈ S, w j * x j

theorem consensusUpdate_fixed_point {ι : Type*} (S : Finset ι) (w : ι → ℝ) (c : ℝ)
    (hsum : ∑ j ∈ S, w j = 1) :
    consensusUpdate S w (fun _ => c) = c := by
  unfold consensusUpdate
  calc ∑ j ∈ S, w j * c = (∑ j ∈ S, w j) * c := (Finset.sum_mul S w c).symm
    _ = 1 * c := by rw [hsum]
    _ = c := one_mul c

theorem consensusUpdate_bounded {ι : Type*} (S : Finset ι) (w x : ι → ℝ)
    (hw : ∀ j ∈ S, 0 ≤ w j) (hsum : ∑ j ∈ S, w j = 1)
    {lo hi : ℝ} (hx : ∀ j ∈ S, lo ≤ x j ∧ x j ≤ hi) :
    lo ≤ consensusUpdate S w x ∧ consensusUpdate S w x ≤ hi := by
  unfold consensusUpdate
  constructor
  · calc lo = (∑ j ∈ S, w j) * lo := by rw [hsum, one_mul]
      _ = ∑ j ∈ S, w j * lo := Finset.sum_mul S w lo
      _ ≤ ∑ j ∈ S, w j * x j :=
          Finset.sum_le_sum (fun j hj => mul_le_mul_of_nonneg_left (hx j hj).1 (hw j hj))
  · calc ∑ j ∈ S, w j * x j
        ≤ ∑ j ∈ S, w j * hi :=
          Finset.sum_le_sum (fun j hj => mul_le_mul_of_nonneg_left (hx j hj).2 (hw j hj))
      _ = (∑ j ∈ S, w j) * hi := (Finset.sum_mul S w hi).symm
      _ = hi := by rw [hsum, one_mul]

theorem two_agent_diameter_contraction {x₁ x₂ alpha : ℝ}
    (ha0 : 0 ≤ alpha) (ha1 : alpha ≤ 1 / 2) :
    |((1 - alpha) * x₁ + alpha * x₂) - (alpha * x₁ + (1 - alpha) * x₂)| =
      (1 - 2 * alpha) * |x₁ - x₂| := by
  have hdiff : ((1 - alpha) * x₁ + alpha * x₂) - (alpha * x₁ + (1 - alpha) * x₂) =
      (1 - 2 * alpha) * (x₁ - x₂) := by ring
  rw [hdiff, abs_mul, abs_of_nonneg (by linarith)]

theorem disagreement_variance_nonneg {ι : Type*} (S : Finset ι) (x : ι → ℝ) (mean : ℝ) :
    0 ≤ ∑ i ∈ S, (x i - mean) ^ 2 :=
  Finset.sum_nonneg (fun _ _ => sq_nonneg _)

end Stratum.Universal.CouncilConvergenceInvariants
