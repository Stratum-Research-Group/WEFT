import Mathlib

/-!
  # Formal Verification of TernaryDotProductBound (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of ternary `{-1, 0, +1}` dot-product kernels:
  unit weight magnitude bounds, L1-norm upper bound, sparsity-weighted L∞
  bound, and activation additivity.
-/

namespace Stratum.Universal.TernaryDotProductBound

/-- Ternary quantized weight alphabet `{-1, 0, +1}`. -/
inductive TernaryWeight
  | neg
  | zero
  | pos
  deriving DecidableEq

/-- Integer interpretation of a ternary weight in `{-1, 0, +1}`. -/
def toInt : TernaryWeight → ℤ
  | .neg => -1
  | .zero => 0
  | .pos => 1

/-- Ternary dot product `∑ i, w[i] * x[i]`. -/
def ternaryDot {n : ℕ} (w : Fin n → TernaryWeight) (x : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, (toInt (w i) : ℝ) * x i

/-- Number of non-zero ternary weights in `w`. -/
def nonZeroCount {n : ℕ} (w : Fin n → TernaryWeight) : ℕ :=
  (Finset.univ.filter fun i => w i ≠ TernaryWeight.zero).card

/-- Every ternary weight has magnitude at most `1`. -/
theorem ternary_abs_le_one (w : TernaryWeight) :
    |(toInt w : ℝ)| ≤ 1 := by
  cases w <;> simp [toInt]

/-- Ternary dot product magnitude is bounded by the L1 norm of activations `∑ |x i|`. -/
theorem ternaryDot_le_l1 {n : ℕ} (w : Fin n → TernaryWeight) (x : Fin n → ℝ) :
    |ternaryDot w x| ≤ ∑ i : Fin n, |x i| := by
  unfold ternaryDot
  calc
    |∑ i : Fin n, (toInt (w i) : ℝ) * x i|
        ≤ ∑ i : Fin n, |(toInt (w i) : ℝ) * x i| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ i : Fin n, |(toInt (w i) : ℝ)| * |x i| := by
        refine Finset.sum_congr rfl fun i _ => abs_mul _ _
    _ ≤ ∑ i : Fin n, 1 * |x i| := by
        refine Finset.sum_le_sum fun i _ =>
          mul_le_mul_of_nonneg_right (ternary_abs_le_one (w i)) (abs_nonneg (x i))
    _ = ∑ i : Fin n, |x i| := by simp

/-- Sparsity-aware L∞ bound: `|⟨w, x⟩| ≤ nnz(w) * M` when `∀ i, |x i| ≤ M`. -/
theorem ternaryDot_le_sparsity_linf {n : ℕ} (w : Fin n → TernaryWeight) (x : Fin n → ℝ)
    (M : ℝ) (hx : ∀ i, |x i| ≤ M) :
    |ternaryDot w x| ≤ (nonZeroCount w : ℝ) * M := by
  unfold ternaryDot nonZeroCount
  have h_sum_eq : ∑ i : Fin n, (toInt (w i) : ℝ) * x i =
      ∑ i ∈ Finset.univ.filter (fun i : Fin n => w i ≠ TernaryWeight.zero),
        (toInt (w i) : ℝ) * x i := by
    symm
    refine Finset.sum_subset (Finset.filter_subset _ _) fun i _ hi => ?_
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, not_not] at hi
    simp [hi, toInt]
  rw [h_sum_eq]
  calc
    |∑ i ∈ Finset.univ.filter (fun i : Fin n => w i ≠ TernaryWeight.zero),
        (toInt (w i) : ℝ) * x i|
        ≤ ∑ i ∈ Finset.univ.filter (fun i : Fin n => w i ≠ TernaryWeight.zero),
            |(toInt (w i) : ℝ) * x i| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i ∈ Finset.univ.filter (fun i : Fin n => w i ≠ TernaryWeight.zero), M := by
        refine Finset.sum_le_sum fun i _ => ?_
        rw [abs_mul]
        calc
          |(toInt (w i) : ℝ)| * |x i| ≤ 1 * M := by
            refine mul_le_mul (ternary_abs_le_one (w i)) (hx i) (abs_nonneg (x i)) (by norm_num)
          _ = M := one_mul M
    _ = (Finset.univ.filter (fun i : Fin n => w i ≠ TernaryWeight.zero)).card * M := by
        simp [Finset.sum_const, nsmul_eq_mul]

/-- Ternary dot product is additive in the activation vector. -/
theorem ternaryDot_add_linear {n : ℕ} (w : Fin n → TernaryWeight) (x y : Fin n → ℝ) :
    ternaryDot w (fun i => x i + y i) = ternaryDot w x + ternaryDot w y := by
  unfold ternaryDot
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  ring

end Stratum.Universal.TernaryDotProductBound
