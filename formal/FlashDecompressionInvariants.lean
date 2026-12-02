import Mathlib

/-!
  # Formal Verification of FlashDecompressionInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of dual-plane bitboard flash decompression:
  ternary decoding in `{-1, 0, 1}`, zero-cancellation on equal planes,
  and 64-bit packed word-count bounds relative to FP16 storage.
-/

namespace Stratum.Universal.FlashDecompressionInvariants

/-- Decode a dual-bitplane `(posPlane, negPlane)` pair into a ternary weight in `{-1, 0, 1}`. -/
def decompressedCode (posPlane negPlane : Bool) : ℤ :=
  (if posPlane then 1 else 0) - (if negPlane then 1 else 0)

/-- Number of 64-bit machine words needed to pack `numWeights` values at `bitsPerWeight` bits. -/
def compressedWordCount (numWeights bitsPerWeight : ℕ) : ℕ :=
  (numWeights * bitsPerWeight + 63) / 64

/-- Number of 64-bit machine words for uncompressed FP16 (16-bit) weights. -/
def fp16WordCount (numWeights : ℕ) : ℕ :=
  (numWeights * 16 + 63) / 64

/-- Dual-plane decoding always produces a ternary integer in `{-1, 0, 1}`. -/
theorem decompressedCode_ternary_range (posPlane negPlane : Bool) :
    -1 ≤ decompressedCode posPlane negPlane ∧ decompressedCode posPlane negPlane ≤ 1 := by
  unfold decompressedCode
  cases posPlane <;> cases negPlane <;> decide

/-- Equal bitplanes cancel out to exact zero. -/
theorem decompressedCode_zero_iff (posPlane negPlane : Bool) (h : posPlane = negPlane) :
    decompressedCode posPlane negPlane = 0 := by
  subst h
  unfold decompressedCode
  cases posPlane <;> decide

/-- Packed word count is at most FP16 word count whenever `bitsPerWeight ≤ 16`. -/
theorem compressed_words_le_fp16 (numWeights bitsPerWeight : ℕ) (h : bitsPerWeight ≤ 16) :
    compressedWordCount numWeights bitsPerWeight ≤ fp16WordCount numWeights := by
  unfold compressedWordCount fp16WordCount
  exact Nat.div_le_div_right (Nat.add_le_add_right (Nat.mul_le_mul_left numWeights h) 63)

/-- When total bits are a multiple of 64, packing incurs zero padding overhead. -/
theorem compressed_words_exact_multiple (numWeights bitsPerWeight : ℕ)
    (h_div : 64 ∣ numWeights * bitsPerWeight) :
    compressedWordCount numWeights bitsPerWeight * 64 = numWeights * bitsPerWeight := by
  unfold compressedWordCount
  rcases h_div with ⟨k, hk⟩
  rw [hk, Nat.mul_comm 64 k]
  have h_div_eq : (k * 64 + 63) / 64 = k := by
    rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_div_left _ _ (by decide : 0 < 64)]
    simp
  rw [h_div_eq]

end Stratum.Universal.FlashDecompressionInvariants
