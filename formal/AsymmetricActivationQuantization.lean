import Mathlib

/-!
  # Formal Verification of AsymmetricActivationQuantization (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of asymmetric affine activation quantization:
  `q(x) = clamp(round(x / scale) + zeroPoint, qmin, qmax)` and
  `dequant(q) = scale * (q - zeroPoint)`.
-/

namespace Stratum.Universal.AsymmetricActivationQuantization

/-- Parameters for asymmetric uniform affine activation quantization. -/
structure AsymQuantParams where
  scale : ℝ
  zeroPoint : ℤ
  qmin : ℤ
  qmax : ℤ
  h_scale : 0 < scale
  h_qrange : qmin ≤ qmax

/-- Integer clamping to `[lo, hi]`. -/
def clampInt (lo hi q : ℤ) : ℤ :=
  max lo (min hi q)

/-- Asymmetric affine quantization of a real activation `x` into `[qmin, qmax]`. -/
noncomputable def quantize (p : AsymQuantParams) (x : ℝ) : ℤ :=
  clampInt p.qmin p.qmax (round (x / p.scale) + p.zeroPoint)

/-- Asymmetric affine dequantization of an integer code `q`. -/
def dequant (p : AsymQuantParams) (q : ℤ) : ℝ :=
  p.scale * ((q - p.zeroPoint : ℤ) : ℝ)

/-- Round-trip quantize-then-dequantize operator. -/
noncomputable def quantDequant (p : AsymQuantParams) (x : ℝ) : ℝ :=
  dequant p (quantize p x)

/-- Minimum representable real activation under `p`. -/
def representableMin (p : AsymQuantParams) : ℝ :=
  dequant p p.qmin

/-- Maximum representable real activation under `p`. -/
def representableMax (p : AsymQuantParams) : ℝ :=
  dequant p p.qmax

/-- Clamping any integer `q` to `[lo, hi]` with `lo ≤ hi` stays within `[lo, hi]`. -/
theorem clampInt_bounds (lo hi q : ℤ) (h : lo ≤ hi) :
    lo ≤ clampInt lo hi q ∧ clampInt lo hi q ≤ hi := by
  unfold clampInt
  exact ⟨le_max_left lo (min hi q), max_le h (min_le_left hi q)⟩

/-- Quantized integer codes always lie in `[p.qmin, p.qmax]`. -/
theorem quantize_in_range (p : AsymQuantParams) (x : ℝ) :
    p.qmin ≤ quantize p x ∧ quantize p x ≤ p.qmax :=
  clampInt_bounds p.qmin p.qmax _ p.h_qrange

/-- Dequantization is monotonically non-decreasing in the integer code. -/
theorem dequant_mono (p : AsymQuantParams) {q₁ q₂ : ℤ} (h : q₁ ≤ q₂) :
    dequant p q₁ ≤ dequant p q₂ := by
  unfold dequant
  apply mul_le_mul_of_nonneg_left _ (le_of_lt p.h_scale)
  exact_mod_cast Int.sub_le_sub_right h p.zeroPoint

/-- Any quantize-dequantize output is bounded by `[representableMin p, representableMax p]`. -/
theorem quantDequant_bounded (p : AsymQuantParams) (x : ℝ) :
    representableMin p ≤ quantDequant p x ∧ quantDequant p x ≤ representableMax p := by
  obtain ⟨hmin, hmax⟩ := quantize_in_range p x
  exact ⟨dequant_mono p hmin, dequant_mono p hmax⟩

/-- Step-size linearity: the distance between two dequantized levels is `scale * |q₁ - q₂|`. -/
theorem dequant_diff_step (p : AsymQuantParams) (q₁ q₂ : ℤ) :
    |dequant p q₁ - dequant p q₂| = p.scale * |(q₁ - q₂ : ℝ)| := by
  unfold dequant
  have h_eq : p.scale * ((q₁ - p.zeroPoint : ℤ) : ℝ) - p.scale * ((q₂ - p.zeroPoint : ℤ) : ℝ) =
      p.scale * ((q₁ : ℝ) - (q₂ : ℝ)) := by
    push_cast
    ring
  rw [h_eq, abs_mul, abs_of_pos p.h_scale]

/-- Unclipped quantization error bound: whenever `round (x / scale) + zeroPoint ∈ [qmin, qmax]`,
    the round-trip reconstruction error is at most `scale / 2`. -/
theorem dequant_quantize_unclipped_error (p : AsymQuantParams) (x : ℝ)
    (hlo : p.qmin ≤ round (x / p.scale) + p.zeroPoint)
    (hhi : round (x / p.scale) + p.zeroPoint ≤ p.qmax) :
    |quantDequant p x - x| ≤ p.scale / 2 := by
  unfold quantDequant quantize clampInt dequant
  rw [min_eq_right hhi, max_eq_right hlo]
  have hs : p.scale ≠ 0 := ne_of_gt p.h_scale
  have h_sub : p.scale * (((round (x / p.scale) + p.zeroPoint - p.zeroPoint : ℤ) : ℝ)) - x =
      p.scale * ((round (x / p.scale) : ℝ) - x / p.scale) := by
    push_cast
    field_simp
    ring
  rw [h_sub, abs_mul, abs_of_pos p.h_scale, abs_sub_comm]
  have h_round : |x / p.scale - (round (x / p.scale) : ℝ)| ≤ 1 / 2 :=
    abs_sub_round (x / p.scale)
  calc
    p.scale * |x / p.scale - (round (x / p.scale) : ℝ)|
        ≤ p.scale * (1 / 2) := mul_le_mul_of_nonneg_left h_round (le_of_lt p.h_scale)
    _ = p.scale / 2 := by ring

/-- Exact zero representation: when `zeroPoint ∈ [qmin, qmax]`, `0` quantizes to `zeroPoint`
    and dequantizes with zero error. -/
theorem asymmetric_zero_point_exact (p : AsymQuantParams)
    (hlo : p.qmin ≤ p.zeroPoint) (hhi : p.zeroPoint ≤ p.qmax) :
    quantize p 0 = p.zeroPoint ∧ quantDequant p 0 = 0 := by
  have hq : quantize p 0 = p.zeroPoint := by
    unfold quantize clampInt
    rw [zero_div, round_zero, zero_add, min_eq_right hhi, max_eq_right hlo]
  refine ⟨hq, ?_⟩
  unfold quantDequant dequant
  rw [hq, sub_self, Int.cast_zero, mul_zero]

end Stratum.Universal.AsymmetricActivationQuantization
