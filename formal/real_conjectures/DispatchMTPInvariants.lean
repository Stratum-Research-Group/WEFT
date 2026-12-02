-- WEFT:PROTECTED (genuine Mathlib module; do not overwrite)
import Mathlib

namespace Weft.DispatchMTP

/-- Multi-Token Prediction (MTP) expected accepted length per forward step:
    with draft acceptance rate `α ∈ [0, 1)`, partial geometric sums satisfy
    `1 ≤ ∑_{k=0}^K α^k` and `(1 - α) * ∑_{k=0}^K α^k ≤ 1`. -/
theorem mtp_expected_tokens_ge_one (α : ℝ) (hα0 : 0 ≤ α) (K : ℕ) :
    1 ≤ ∑ k ∈ Finset.range (K + 1), α ^ k := by
  rw [Finset.sum_range_succ']
  have h_rest : 0 ≤ ∑ k ∈ Finset.range K, α ^ (k + 1) :=
    Finset.sum_nonneg (fun k _ => pow_nonneg hα0 (k + 1))
  simp only [pow_zero]
  linarith

theorem mtp_expected_tokens_upper (α : ℝ) (hα0 : 0 ≤ α) (hα1 : α < 1) (K : ℕ) :
    ∑ k ∈ Finset.range (K + 1), α ^ k ≤ 1 / (1 - α) := by
  have h1a : 0 < 1 - α := sub_pos.mpr hα1
  have h_geom : (∑ k ∈ Finset.range (K + 1), α ^ k) * (1 - α) = 1 - α ^ (K + 1) := by
    induction K with
    | zero => simp
    | succ k ih =>
      rw [Finset.sum_range_succ, add_mul, ih]
      ring
  have h_pow : 0 ≤ α ^ (K + 1) := pow_nonneg hα0 (K + 1)
  have h_le : (∑ k ∈ Finset.range (K + 1), α ^ k) * (1 - α) ≤ 1 := by linarith
  exact (le_div_iff₀ h1a).mpr h_le

end Weft.DispatchMTP
