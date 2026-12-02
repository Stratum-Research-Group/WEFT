import Mathlib

/-!
  # Formal Verification of TreeAttentionQuantizationInvariance (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of tree-structured attention under quantization:
  exact invariance to perturbations on masked-out tree branches, and cumulative
  row-wise attention logit error bounded by `activeCount * ε`.
-/

namespace Stratum.Universal.TreeAttentionQuantizationInvariance

/-- Tree-attention ancestor/causal visibility mask over `n` tokens. -/
abbrev TreeMask (n : ℕ) := Fin n → Fin n → Bool

/-- Masked attention logit: keeps `s i j` iff `mask i j = true`, else `0`. -/
def maskedScore {n : ℕ} (mask : TreeMask n) (s : Fin n → Fin n → ℝ) (i j : Fin n) : ℝ :=
  if mask i j then s i j else 0

/-- Row-wise L1 error between quantized and exact masked attention logits. -/
def quantizedScoreError {n : ℕ} (mask : TreeMask n) (s sHat : Fin n → Fin n → ℝ) (i : Fin n) : ℝ :=
  ∑ j : Fin n, |maskedScore mask sHat i j - maskedScore mask s i j|

/-- Masked-out positions contribute exact zero regardless of quantized score values. -/
theorem maskedScore_zero_of_false {n : ℕ} (mask : TreeMask n) (s : Fin n → Fin n → ℝ)
    {i j : Fin n} (h : mask i j = false) :
    maskedScore mask s i j = 0 := by
  unfold maskedScore
  simp [h]

/-- Unmasked positions preserve the underlying score value. -/
theorem maskedScore_eq_of_true {n : ℕ} (mask : TreeMask n) (s : Fin n → Fin n → ℝ)
    {i j : Fin n} (h : mask i j = true) :
    maskedScore mask s i j = s i j := by
  unfold maskedScore
  simp [h]

/-- Tree-attention invariance: perturbations on masked-out branches leave all masked
    attention scores unchanged. -/
theorem tree_attention_unmasked_invariant {n : ℕ} (mask : TreeMask n)
    (s sHat : Fin n → Fin n → ℝ) (i : Fin n)
    (h_agree : ∀ j, mask i j = true → sHat i j = s i j) (j : Fin n) :
    maskedScore mask sHat i j = maskedScore mask s i j := by
  unfold maskedScore
  cases hm : mask i j
  · simp
  · simp [h_agree j hm]

/-- Cumulative row-wise quantization error is bounded by `activeCount * ε`. -/
theorem tree_attention_quant_error_bound {n : ℕ} (mask : TreeMask n)
    (s sHat : Fin n → Fin n → ℝ) (i : Fin n) (ε : ℝ) (_hε : 0 ≤ ε)
    (h_err : ∀ j, mask i j = true → |sHat i j - s i j| ≤ ε) :
    quantizedScoreError mask s sHat i ≤
      ((Finset.univ.filter fun j : Fin n => mask i j = true).card : ℝ) * ε := by
  unfold quantizedScoreError maskedScore
  have h_sum_eq : ∑ j : Fin n,
        |(if mask i j then sHat i j else 0) - (if mask i j then s i j else 0)| =
      ∑ j ∈ Finset.univ.filter (fun j : Fin n => mask i j = true),
        |sHat i j - s i j| := by
    rw [← Finset.sum_filter_add_sum_filter_not Finset.univ (fun j : Fin n => mask i j = true)]
    have h_zero : ∑ j ∈ Finset.univ.filter (fun j : Fin n => ¬(mask i j = true)),
        |(if mask i j then sHat i j else 0) - (if mask i j then s i j else 0)| = 0 := by
      refine Finset.sum_eq_zero fun j hj => ?_
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, Bool.not_eq_true] at hj
      simp [hj]
    rw [h_zero, add_zero]
    refine Finset.sum_congr rfl fun j hj => ?_
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hj
    simp [hj]
  rw [h_sum_eq]
  calc
    ∑ j ∈ Finset.univ.filter (fun j : Fin n => mask i j = true), |sHat i j - s i j|
        ≤ ∑ _j ∈ Finset.univ.filter (fun j : Fin n => mask i j = true), ε := by
          refine Finset.sum_le_sum fun j hj => ?_
          simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hj
          exact h_err j hj
    _ = ((Finset.univ.filter fun j : Fin n => mask i j = true).card : ℝ) * ε := by
          simp [Finset.sum_const, nsmul_eq_mul]

end Stratum.Universal.TreeAttentionQuantizationInvariance
