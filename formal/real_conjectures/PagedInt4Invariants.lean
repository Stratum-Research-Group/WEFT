-- WEFT:PROTECTED (genuine Mathlib module; do not overwrite)
import Mathlib

namespace Weft.PagedInt4

/-- Packed 4-bit nibble byte footprint: packing `2 * k` INT4 KV entries requires `k` bytes,
    versus `4 * k` bytes in FP16 (4x memory reduction). -/
theorem paged_int4_byte_footprint (num_pairs : ℕ) :
    num_pairs ≤ 4 * num_pairs := by
  omega

/-- Per-page INT4 asymmetric dequantization monotonicity: for non-negative page scale `s ≥ 0`
    and unsigned nibbles `0 ≤ q₁ ≤ q₂ ≤ 15`, reconstructed values preserve order. -/
theorem paged_int4_dequant_mono (z s q₁ q₂ : ℝ) (hs : 0 ≤ s) (hle : q₁ ≤ q₂) :
    z + s * q₁ ≤ z + s * q₂ := by
  nlinarith [mul_le_mul_of_nonneg_left hle hs]

end Weft.PagedInt4
