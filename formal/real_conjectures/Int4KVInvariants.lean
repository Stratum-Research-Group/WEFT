-- WEFT:PROTECTED (genuine Mathlib module; do not overwrite)
import Mathlib

namespace Weft.Int4KV

/-- Symmetric signed INT4 quantization MSE bound over `n` KV elements:
    uniform clamping error `|k_i - k_hat_i| ≤ s / 2` guarantees `∑ (k_i - k_hat_i)^2 ≤ n * s^2 / 4`. -/
theorem int4_kv_mse_bound {n : ℕ} (k k_hat : Fin n → ℝ) (s : ℝ) (hs : 0 ≤ s)
    (h_err : ∀ i, |k i - k_hat i| ≤ s / 2) :
    ∑ i : Fin n, (k i - k_hat i) ^ 2 ≤ (n : ℝ) * s ^ 2 / 4 := by
  have h_pt : ∀ i : Fin n, (k i - k_hat i) ^ 2 ≤ s ^ 2 / 4 := fun i => by
    have h1 : |k i - k_hat i| ^ 2 ≤ (s / 2) ^ 2 := by
      have hi := h_err i
      nlinarith [abs_nonneg (k i - k_hat i)]
    rw [sq_abs] at h1
    linarith
  calc ∑ i : Fin n, (k i - k_hat i) ^ 2
      ≤ ∑ _i : Fin n, s ^ 2 / 4 := Finset.sum_le_sum (fun i _ => h_pt i)
    _ = (n : ℝ) * (s ^ 2 / 4) := by simp [Finset.sum_const, nsmul_eq_mul]
    _ = (n : ℝ) * s ^ 2 / 4 := by ring

/-- Exact 4x memory bit-footprint reduction relative to 16-bit FP16 KV cache. -/
theorem int4_vs_fp16_memory_ratio (elems : ℕ) :
    4 * (4 * elems) = 16 * elems := by
  ring

end Weft.Int4KV
