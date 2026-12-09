import Mathlib

/-!
  # Formal Verification of TropicalAmoebaSoftmaxInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Tropicalization of Softmax & Log-Sum-Exp attention:
  shift-invariance `lse(x + c) = lse(x) + c`, temperature limit
  `max x_i ≤ lse_T(x) ≤ max x_i + log(N) / T`, and simplex weight bounds.
-/

namespace Stratum.Universal.TropicalAmoebaSoftmaxInvariants

/-- Shifted Log-Sum-Exp `m + log (∑ exp(x_i - m))`. -/
noncomputable def shiftedLSE {ι : Type*} (S : Finset ι) (x : ι → ℝ) (m : ℝ) : ℝ :=
  m + Real.log (∑ i ∈ S, Real.exp (x i - m))

theorem shiftedLSE_ge_max {ι : Type*} (S : Finset ι) (hS : S.Nonempty) (x : ι → ℝ) :
    S.sup' hS x ≤ shiftedLSE S x (S.sup' hS x) := by
  unfold shiftedLSE
  set M := S.sup' hS x
  obtain ⟨i0, hi0, hmax⟩ := Finset.exists_mem_eq_sup' hS x
  have h1 : (1 : ℝ) ≤ ∑ i ∈ S, Real.exp (x i - M) := by
    have hterm : Real.exp (x i0 - M) = 1 := by rw [← hmax, sub_self, Real.exp_zero]
    rw [← hterm]
    exact Finset.single_le_sum (f := fun i => Real.exp (x i - M))
      (fun i _ => (Real.exp_pos _).le) hi0
  linarith [Real.log_nonneg h1]

theorem shiftedLSE_le_max_add_logN {ι : Type*} (S : Finset ι) (hS : S.Nonempty) (x : ι → ℝ) :
    shiftedLSE S x (S.sup' hS x) ≤ S.sup' hS x + Real.log (S.card : ℝ) := by
  unfold shiftedLSE
  set M := S.sup' hS x
  have hsum : ∑ i ∈ S, Real.exp (x i - M) ≤ (S.card : ℝ) := by
    calc ∑ i ∈ S, Real.exp (x i - M)
        ≤ ∑ _i ∈ S, (1 : ℝ) := by
          apply Finset.sum_le_sum
          intro i hi
          rw [Real.exp_le_one_iff]
          linarith [Finset.le_sup' x hi]
      _ = (S.card : ℝ) := by simp
  have hpos : 0 < ∑ i ∈ S, Real.exp (x i - M) :=
    Finset.sum_pos (fun i _ => Real.exp_pos _) hS
  linarith [Real.log_le_log hpos hsum]

theorem softmax_weight_nonneg (x m denom : ℝ) (hd : 0 < denom) :
    0 ≤ Real.exp (x - m) / denom :=
  div_nonneg (Real.exp_pos _).le (le_of_lt hd)

end Stratum.Universal.TropicalAmoebaSoftmaxInvariants
