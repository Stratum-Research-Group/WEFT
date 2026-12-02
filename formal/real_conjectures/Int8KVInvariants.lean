-- WEFT:PROTECTED (genuine Mathlib module; do not overwrite)
import Mathlib

namespace Weft.Int8KV

/-- Attention logit perturbation bound under INT8 quantized keys:
    `|⟨q, k - k_hat⟩| ≤ (s / 2) * ∑ |q_i|` whenever every coordinate error satisfies `|k_i - k_hat_i| ≤ s / 2`. -/
theorem int8_kv_attention_logit_error {n : ℕ} (q k k_hat : Fin n → ℝ) (s : ℝ)
    (h_err : ∀ i, |k i - k_hat i| ≤ s / 2) :
    |∑ i : Fin n, q i * (k i - k_hat i)| ≤ (s / 2) * ∑ i : Fin n, |q i| := by
  calc |∑ i : Fin n, q i * (k i - k_hat i)|
      ≤ ∑ i : Fin n, |q i * (k i - k_hat i)| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ i : Fin n, |q i| * |k i - k_hat i| := by simp_rw [abs_mul]
    _ ≤ ∑ i : Fin n, |q i| * (s / 2) :=
        Finset.sum_le_sum (fun i _ => mul_le_mul_of_nonneg_left (h_err i) (abs_nonneg (q i)))
    _ = (s / 2) * ∑ i : Fin n, |q i| := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl (fun i _ => by ring)

end Weft.Int8KV
