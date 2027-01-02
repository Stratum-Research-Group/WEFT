-- WEFT:PROTECTED (genuine Mathlib module; do not overwrite)
import Mathlib

namespace Weft.TernaryFlash

/-- Exact Ternary FlashAttention QK score bound: for ternary keys `t_i ∈ {-1, 0, 1}`,
    the unscaled attention logit `|∑ q_i * t_i| ≤ ∑ |q_i|`. -/
theorem ternary_flash_qk_bound {d : ℕ} (q t : Fin d → ℝ)
    (ht : ∀ i, t i = -1 ∨ t i = 0 ∨ t i = 1) :
    |∑ i : Fin d, q i * t i| ≤ ∑ i : Fin d, |q i| := by
  have h_pt : ∀ i : Fin d, |q i * t i| ≤ |q i| := fun i => by
    rw [abs_mul]
    rcases ht i with h | h | h <;> rw [h] <;> simp
  calc |∑ i : Fin d, q i * t i|
      ≤ ∑ i : Fin d, |q i * t i| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i : Fin d, |q i| := Finset.sum_le_sum (fun i _ => h_pt i)

end Weft.TernaryFlash
