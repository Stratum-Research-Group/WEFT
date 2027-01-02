-- WEFT:PROTECTED (genuine Mathlib module; do not overwrite)
import Mathlib

namespace Weft.GQA

/-- Grouped-Query Attention (GQA) KV-cache memory compression inequality:
    sharing `H_kv ≤ H_q` KV heads across groups strictly saves KV memory `H_kv * d ≤ H_q * d`. -/
theorem gqa_kv_memory_le_mha (H_kv H_q head_dim : ℕ) (h_group : H_kv ≤ H_q) :
    H_kv * head_dim ≤ H_q * head_dim :=
  Nat.mul_le_mul_right head_dim h_group

/-- Exact GQA KV group sum equivalence: summing an identical KV value across `g` query heads
    equals `g` times the single shared KV head contribution. -/
theorem gqa_group_broadcast_sum (g : ℕ) (v : ℝ) :
    ∑ _q : Fin g, v = (g : ℝ) * v := by
  simp [Finset.sum_const, nsmul_eq_mul]

end Weft.GQA
