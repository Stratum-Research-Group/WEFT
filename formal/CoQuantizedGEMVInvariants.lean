import Mathlib

/-!
  # Formal Verification of CoQuantizedGEMVInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of co-quantized GEMV kernels:
  integer inner-product accumulation with factored outer scales,
  additivity, zero-weight annihilation, and bilinear quantization error bounds.
-/

namespace Stratum.Universal.CoQuantizedGEMVInvariants

/-- Outer scale pair for co-quantized weight × activation GEMV. -/
structure CoQuantBlock where
  weightScale : ℝ
  actScale : ℝ
  h_ws : 0 ≤ weightScale
  h_as : 0 ≤ actScale

/-- Integer inner product accumulated in int32 registers. -/
def intDot {n : ℕ} (w q : Fin n → ℤ) : ℤ :=
  ∑ i : Fin n, w i * q i

/-- Co-quantized real dot product with factored outer weight and activation scales. -/
def coQuantDot {n : ℕ} (blk : CoQuantBlock) (w q : Fin n → ℤ) : ℝ :=
  blk.weightScale * blk.actScale * ∑ i : Fin n, (w i : ℝ) * (q i : ℝ)

/-- Exact factorization: integer accumulation followed by outer scale multiplication
    equals summing the scaled products. -/
theorem coQuantDot_int_factorization {n : ℕ} (blk : CoQuantBlock) (w q : Fin n → ℤ) :
    coQuantDot blk w q = blk.weightScale * blk.actScale * ((intDot w q : ℤ) : ℝ) := by
  unfold coQuantDot intDot
  push_cast
  rfl

/-- Zero weights annihilate the co-quantized dot product. -/
theorem coQuantDot_zero_weights {n : ℕ} (blk : CoQuantBlock) (q : Fin n → ℤ) :
    coQuantDot blk (fun _ => 0) q = 0 := by
  unfold coQuantDot
  simp

/-- Co-quantized GEMV is additive in the quantized activation vector. -/
theorem coQuantDot_add_act {n : ℕ} (blk : CoQuantBlock) (w q₁ q₂ : Fin n → ℤ) :
    coQuantDot blk w (fun i => q₁ i + q₂ i) =
      coQuantDot blk w q₁ + coQuantDot blk w q₂ := by
  unfold coQuantDot
  have h_sum : (∑ i : Fin n, (w i : ℝ) * ((q₁ i + q₂ i : ℤ) : ℝ)) =
      (∑ i : Fin n, (w i : ℝ) * (q₁ i : ℝ)) + (∑ i : Fin n, (w i : ℝ) * (q₂ i : ℝ)) := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    push_cast
    ring
  rw [h_sum]
  ring

/-- Bilinear quantization error bound for co-quantized dot product `⟨wHat, xHat⟩ - ⟨w, x⟩`. -/
theorem coQuantDot_error_bound {n : ℕ} (wHat xHat w x : Fin n → ℝ) (εw εx : ℝ)
    (hw : ∀ i, |wHat i - w i| ≤ εw) (hx : ∀ i, |xHat i - x i| ≤ εx) :
    |∑ i : Fin n, wHat i * xHat i - ∑ i : Fin n, w i * x i| ≤
      ∑ i : Fin n, (|wHat i| * εx + εw * |x i|) := by
  have h_eq : ∑ i : Fin n, wHat i * xHat i - ∑ i : Fin n, w i * x i =
      ∑ i : Fin n, (wHat i * (xHat i - x i) + (wHat i - w i) * x i) := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    ring
  rw [h_eq]
  calc
    |∑ i : Fin n, (wHat i * (xHat i - x i) + (wHat i - w i) * x i)|
        ≤ ∑ i : Fin n, |wHat i * (xHat i - x i) + (wHat i - w i) * x i| :=
          Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i : Fin n, (|wHat i| * εx + εw * |x i|) := by
        refine Finset.sum_le_sum fun i _ => ?_
        calc
          |wHat i * (xHat i - x i) + (wHat i - w i) * x i|
              ≤ |wHat i * (xHat i - x i)| + |(wHat i - w i) * x i| := abs_add_le _ _
          _ = |wHat i| * |xHat i - x i| + |wHat i - w i| * |x i| := by
              rw [abs_mul, abs_mul]
          _ ≤ |wHat i| * εx + εw * |x i| := add_le_add
              (mul_le_mul_of_nonneg_left (hx i) (abs_nonneg (wHat i)))
              (mul_le_mul_of_nonneg_right (hw i) (abs_nonneg (x i)))

end Stratum.Universal.CoQuantizedGEMVInvariants
