import Mathlib

/-!
  # Formal Verification of PagedKVCacheQuantization (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of paged KV-cache quantization:
  bit-width memory savings relative to FP16 pages, symmetric dequantization
  linearity, and query-key inner-product quantization error bounds.
-/

namespace Stratum.Universal.PagedKVCacheQuantization

/-- Configuration for a quantized paged KV-cache block. -/
structure PagedQuantConfig where
  pageSize : ℕ
  bits : ℕ
  h_pageSize : 0 < pageSize
  h_bits : 0 < bits

/-- Byte footprint of an uncompressed FP16 KV-cache page for a single head. -/
def fp16PageBytes (cfg : PagedQuantConfig) (headDim : ℕ) : ℕ :=
  cfg.pageSize * headDim * 2

/-- Bit footprint of a `cfg.bits`-bit quantized KV-cache page for a single head. -/
def quantPageBits (cfg : PagedQuantConfig) (headDim : ℕ) : ℕ :=
  cfg.pageSize * headDim * cfg.bits

/-- Symmetric per-page dequantization of integer key/value codes. -/
def quantSymmetric {n : ℕ} (scale : ℝ) (q : Fin n → ℤ) (i : Fin n) : ℝ :=
  scale * (q i : ℝ)

/-- Quantized page bit footprint is at most the FP16 page bit footprint whenever `bits ≤ 16`. -/
theorem quant_page_bits_le_fp16 (cfg : PagedQuantConfig) (headDim : ℕ) (h : cfg.bits ≤ 16) :
    quantPageBits cfg headDim ≤ fp16PageBytes cfg headDim * 8 := by
  unfold quantPageBits fp16PageBytes
  calc
    cfg.pageSize * headDim * cfg.bits
        ≤ cfg.pageSize * headDim * 16 := Nat.mul_le_mul_left _ h
    _ = cfg.pageSize * headDim * 2 * 8 := by ring

/-- Dequantizing a zero-initialized KV slot produces exact zero. -/
theorem paged_kv_zero_key_exact {n : ℕ} (scale : ℝ) (i : Fin n) :
    quantSymmetric scale (fun _ => 0) i = 0 := by
  unfold quantSymmetric
  simp

/-- Magnitude of a symmetrically dequantized key/value entry under non-negative scale. -/
theorem paged_kv_scale_nonneg {n : ℕ} (scale : ℝ) (hscale : 0 ≤ scale)
    (q : Fin n → ℤ) (i : Fin n) :
    |quantSymmetric scale q i| = scale * |(q i : ℝ)| := by
  unfold quantSymmetric
  rw [abs_mul, abs_of_nonneg hscale]

/-- Query-key attention logit error under coordinate-wise key quantization error `≤ ε`. -/
theorem paged_kv_dot_error_bound {n : ℕ} (q k kHat : Fin n → ℝ) (ε : ℝ)
    (hε : ∀ i, |kHat i - k i| ≤ ε) :
    |∑ i : Fin n, q i * kHat i - ∑ i : Fin n, q i * k i| ≤ ε * ∑ i : Fin n, |q i| := by
  have h_eq : ∑ i : Fin n, q i * kHat i - ∑ i : Fin n, q i * k i =
      ∑ i : Fin n, q i * (kHat i - k i) := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    ring
  rw [h_eq, Finset.mul_sum]
  calc
    |∑ i : Fin n, q i * (kHat i - k i)|
        ≤ ∑ i : Fin n, |q i * (kHat i - k i)| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ i : Fin n, |q i| * |kHat i - k i| := by
        refine Finset.sum_congr rfl fun i _ => abs_mul _ _
    _ ≤ ∑ i : Fin n, ε * |q i| := by
        refine Finset.sum_le_sum fun i _ => ?_
        rw [mul_comm ε |q i|]
        exact mul_le_mul_of_nonneg_left (hε i) (abs_nonneg (q i))

end Stratum.Universal.PagedKVCacheQuantization
