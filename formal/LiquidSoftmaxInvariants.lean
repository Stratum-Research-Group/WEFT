import Mathlib

/-!
  # Formal Verification of LiquidSoftmaxInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of numerically-stabilized softmax:
  strict positivity of the partition function, probability simplex
  normalization (`0 ≤ w_i ≤ 1`, `∑ w_i = 1`), and shift invariance
  under constant logit subtraction `z - c`.
-/

namespace Stratum.Universal.LiquidSoftmaxInvariants

/-- Normalized exponential softmax weight at coordinate `i`. -/
noncomputable def softmaxWeight {n : ℕ} (z : Fin n → ℝ) (i : Fin n) : ℝ :=
  Real.exp (z i) / ∑ j : Fin n, Real.exp (z j)

/-- The softmax partition function `∑ exp(z j)` is strictly positive for `n > 0`. -/
theorem softmax_denom_pos {n : ℕ} (hn : 0 < n) (z : Fin n → ℝ) :
    0 < ∑ j : Fin n, Real.exp (z j) := by
  have : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  exact Finset.sum_pos (fun j _ => Real.exp_pos (z j)) Finset.univ_nonempty

/-- Every softmax weight is non-negative. -/
theorem softmax_nonneg {n : ℕ} (hn : 0 < n) (z : Fin n → ℝ) (i : Fin n) :
    0 ≤ softmaxWeight z i := by
  unfold softmaxWeight
  exact div_nonneg (le_of_lt (Real.exp_pos (z i))) (le_of_lt (softmax_denom_pos hn z))

/-- Softmax weights sum to `1` over `Fin n` for `n > 0`. -/
theorem softmax_sum_one {n : ℕ} (hn : 0 < n) (z : Fin n → ℝ) :
    ∑ i : Fin n, softmaxWeight z i = 1 := by
  unfold softmaxWeight
  have h_pos : (∑ j : Fin n, Real.exp (z j)) ≠ 0 := ne_of_gt (softmax_denom_pos hn z)
  rw [← Finset.sum_div, div_self h_pos]

/-- Every softmax weight is bounded above by `1`. -/
theorem softmax_le_one {n : ℕ} (hn : 0 < n) (z : Fin n → ℝ) (i : Fin n) :
    softmaxWeight z i ≤ 1 := by
  unfold softmaxWeight
  have h_pos : 0 < ∑ j : Fin n, Real.exp (z j) := softmax_denom_pos hn z
  rw [div_le_one h_pos]
  exact Finset.single_le_sum (fun j _ => le_of_lt (Real.exp_pos (z j))) (Finset.mem_univ i)

/-- Subtracting any constant `c` from all logits leaves softmax weights unchanged. -/
theorem softmax_shift_invariant {n : ℕ} (_hn : 0 < n) (z : Fin n → ℝ) (c : ℝ) (i : Fin n) :
    softmaxWeight (fun j => z j - c) i = softmaxWeight z i := by
  unfold softmaxWeight
  have h_exp : ∀ j : Fin n, Real.exp (z j - c) = Real.exp (-c) * Real.exp (z j) := by
    intro j
    rw [sub_eq_add_neg, Real.exp_add, mul_comm]
  simp_rw [h_exp, ← Finset.mul_sum]
  have h_ne : Real.exp (-c) ≠ 0 := ne_of_gt (Real.exp_pos (-c))
  exact mul_div_mul_left _ _ h_ne

end Stratum.Universal.LiquidSoftmaxInvariants
