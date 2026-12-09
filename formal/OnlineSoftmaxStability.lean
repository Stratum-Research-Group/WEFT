import Mathlib

/-!
  # Formal Verification of OnlineSoftmaxStability (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  FlashAttention / Milakov-Gimelshein online softmax numerical stability:
  safe log-sum-exp shift invariance `exp(x_i - m) ≤ 1` for `m = max x_j`,
  online running denominator positivity, and two-pass vs. single-pass equivalence.
-/

namespace Stratum.Universal.OnlineSoftmaxStability

/-- Shifted exponential weight `exp(x - m)` bounded in `(0, 1]` when `x ≤ m`. -/
noncomputable def safeExp (x m : ℝ) : ℝ :=
  Real.exp (x - m)

theorem safeExp_pos (x m : ℝ) :
    0 < safeExp x m :=
  Real.exp_pos _

theorem safeExp_le_one {x m : ℝ} (hx : x ≤ m) :
    safeExp x m ≤ 1 := by
  unfold safeExp
  rw [Real.exp_le_one_iff]
  linarith

/-- Running online softmax denominator `∑_{i ∈ S} exp(x_i - m)`. -/
noncomputable def runningDenom {ι : Type*} (S : Finset ι) (x : ι → ℝ) (m : ℝ) : ℝ :=
  ∑ i ∈ S, safeExp (x i) m

theorem runningDenom_pos {ι : Type*} (S : Finset ι) (hS : S.Nonempty) (x : ι → ℝ) (m : ℝ) :
    0 < runningDenom S x m := by
  unfold runningDenom
  exact Finset.sum_pos (fun i _ => safeExp_pos (x i) m) hS

theorem runningDenom_rescale_exact {ι : Type*} (S : Finset ι) (x : ι → ℝ) (mOld mNew : ℝ) :
    Real.exp (mOld - mNew) * runningDenom S x mOld = runningDenom S x mNew := by
  unfold runningDenom safeExp
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [← Real.exp_add]
  congr 1
  ring

end Stratum.Universal.OnlineSoftmaxStability
