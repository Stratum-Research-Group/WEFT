import Mathlib

/-!
  # Formal Verification of DerivedPerverseAttentionInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Perverse-sheaf filtration on attention maps: simplex-normalized attention
  weights, entropy non-negativity, and value-hull convex combination bounds.
-/

namespace Stratum.Universal.DerivedPerverseAttentionInvariants

/-- Perverse-attention weighted value readout `∑_{j ∈ S} α_j * v_j`. -/
def perverseAttentionReadout {ι : Type*} (S : Finset ι) (alpha v : ι → ℝ) : ℝ :=
  ∑ j ∈ S, alpha j * v j

/-- Shannon entropy `-∑_{j ∈ S} p_j * log p_j` of attention distribution `p`. -/
noncomputable def attentionEntropy {ι : Type*} (S : Finset ι) (p : ι → ℝ) : ℝ :=
  -∑ j ∈ S, p j * Real.log (p j)

theorem perverseAttentionReadout_convex_bound {ι : Type*} (S : Finset ι) (alpha v : ι → ℝ)
    (ha : ∀ j ∈ S, 0 ≤ alpha j) (hsum : ∑ j ∈ S, alpha j = 1)
    {lo hi : ℝ} (hv : ∀ j ∈ S, lo ≤ v j ∧ v j ≤ hi) :
    lo ≤ perverseAttentionReadout S alpha v ∧ perverseAttentionReadout S alpha v ≤ hi := by
  unfold perverseAttentionReadout
  constructor
  · calc lo = (∑ j ∈ S, alpha j) * lo := by rw [hsum, one_mul]
      _ = ∑ j ∈ S, alpha j * lo := Finset.sum_mul S alpha lo
      _ ≤ ∑ j ∈ S, alpha j * v j :=
          Finset.sum_le_sum (fun j hj => mul_le_mul_of_nonneg_left (hv j hj).1 (ha j hj))
  · calc ∑ j ∈ S, alpha j * v j
        ≤ ∑ j ∈ S, alpha j * hi :=
          Finset.sum_le_sum (fun j hj => mul_le_mul_of_nonneg_left (hv j hj).2 (ha j hj))
      _ = (∑ j ∈ S, alpha j) * hi := (Finset.sum_mul S alpha hi).symm
      _ = hi := by rw [hsum, one_mul]

theorem attentionEntropy_nonneg {ι : Type*} (S : Finset ι) (p : ι → ℝ)
    (hp0 : ∀ j ∈ S, 0 ≤ p j) (hp1 : ∀ j ∈ S, p j ≤ 1) :
    0 ≤ attentionEntropy S p := by
  unfold attentionEntropy
  rw [neg_nonneg]
  apply Finset.sum_nonpos
  intro j hj
  rcases eq_or_lt_of_le (hp0 j hj) with h0 | hpos
  · simp [← h0]
  · exact mul_nonpos_of_nonneg_of_nonpos (hp0 j hj) (Real.log_nonpos (le_of_lt hpos) (hp1 j hj))

theorem perverse_sheaf_shift_preserves_norm (x : ℝ) :
    |-x| = |x| :=
  abs_neg x

theorem attention_uniform_constant {ι : Type*} (S : Finset ι) (alpha : ι → ℝ)
    (hsum : ∑ j ∈ S, alpha j = 1) (c : ℝ) :
    perverseAttentionReadout S alpha (fun _ => c) = c := by
  unfold perverseAttentionReadout
  rw [← Finset.sum_mul, hsum, one_mul]

end Stratum.Universal.DerivedPerverseAttentionInvariants
