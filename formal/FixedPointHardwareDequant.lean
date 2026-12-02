import Mathlib

/-!
  # Formal Verification of FixedPointHardwareDequant (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of fixed-point Q-format hardware dequantization:
  equivalence of integer multiply-and-shift `(m * q) / 2^f` with real-valued
  scale multiplication `(m / 2^f) * q`, linearity, and Q-format representation error.
-/

namespace Stratum.Universal.FixedPointHardwareDequant

/-- Real value of a fixed-point `Q(m, fracBits)` integer `raw / 2^fracBits`. -/
noncomputable def fixedToReal (fracBits : ℕ) (raw : ℤ) : ℝ :=
  (raw : ℝ) / (2 : ℝ) ^ fracBits

/-- Hardware integer multiply-then-shift dequantization: `(mantissa * q) / 2^fracBits`. -/
noncomputable def hwDequantMulShift (mantissa : ℤ) (fracBits : ℕ) (q : ℤ) : ℝ :=
  ((mantissa * q : ℤ) : ℝ) / (2 : ℝ) ^ fracBits

/-- Precomputed real scale factor `mantissa / 2^fracBits`. -/
noncomputable def hwDequantScale (mantissa : ℤ) (fracBits : ℕ) : ℝ :=
  fixedToReal fracBits mantissa

/-- The fixed-point radix denominator `2^fracBits` is strictly positive. -/
theorem fixedToReal_pos_denom (fracBits : ℕ) : (0 : ℝ) < (2 : ℝ) ^ fracBits :=
  pow_pos (by norm_num) fracBits

/-- Hardware multiply-shift dequantization equals real-valued scale multiplication. -/
theorem hwDequant_mul_shift_equiv (mantissa : ℤ) (fracBits : ℕ) (q : ℤ) :
    hwDequantMulShift mantissa fracBits q = hwDequantScale mantissa fracBits * (q : ℝ) := by
  unfold hwDequantMulShift hwDequantScale fixedToReal
  push_cast
  ring

/-- Hardware dequantization is additive in the quantized integer operand. -/
theorem hwDequant_add_linear (mantissa : ℤ) (fracBits : ℕ) (q₁ q₂ : ℤ) :
    hwDequantMulShift mantissa fracBits (q₁ + q₂) =
      hwDequantMulShift mantissa fracBits q₁ + hwDequantMulShift mantissa fracBits q₂ := by
  unfold hwDequantMulShift
  push_cast
  ring

/-- Dequantizing zero yields zero regardless of scale mantissa or shift width. -/
theorem hwDequant_zero (mantissa : ℤ) (fracBits : ℕ) :
    hwDequantMulShift mantissa fracBits 0 = 0 := by
  unfold hwDequantMulShift
  simp

/-- Fixed-point `Q(fracBits)` quantization error is bounded by `1 / 2^(fracBits + 1)`. -/
theorem fixedToReal_rounding_error (fracBits : ℕ) (x : ℝ) :
    |fixedToReal fracBits (round (x * (2 : ℝ) ^ fracBits)) - x| ≤ 1 / (2 : ℝ) ^ (fracBits + 1) := by
  unfold fixedToReal
  have hpos : (0 : ℝ) < (2 : ℝ) ^ fracBits := fixedToReal_pos_denom fracBits
  have hne : (2 : ℝ) ^ fracBits ≠ 0 := ne_of_gt hpos
  have h_eq : (round (x * (2 : ℝ) ^ fracBits) : ℝ) / (2 : ℝ) ^ fracBits - x =
      ((round (x * (2 : ℝ) ^ fracBits) : ℝ) - x * (2 : ℝ) ^ fracBits) / (2 : ℝ) ^ fracBits := by
    field_simp
  rw [h_eq, abs_div, abs_of_pos hpos, abs_sub_comm]
  have h_round : |x * (2 : ℝ) ^ fracBits - (round (x * (2 : ℝ) ^ fracBits) : ℝ)| ≤ 1 / 2 :=
    abs_sub_round (x * (2 : ℝ) ^ fracBits)
  calc
    |x * (2 : ℝ) ^ fracBits - (round (x * (2 : ℝ) ^ fracBits) : ℝ)| / (2 : ℝ) ^ fracBits
        ≤ (1 / 2) / (2 : ℝ) ^ fracBits := div_le_div_of_nonneg_right h_round (le_of_lt hpos)
    _ = 1 / (2 : ℝ) ^ (fracBits + 1) := by
        rw [pow_succ']
        ring

end Stratum.Universal.FixedPointHardwareDequant
