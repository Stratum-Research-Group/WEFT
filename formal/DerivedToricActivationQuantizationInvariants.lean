import Mathlib

/-!
  # Formal Verification of DerivedToricActivationQuantizationInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Toric-lattice activation quantization: symmetric b-bit uniform quantization
  scale `Δ = xmax / (2^(b-1) - 1)`, rounding error bound `|q(x) - x| ≤ Δ/2`,
  and zero-point preservation.
-/

namespace Stratum.Universal.DerivedToricActivationQuantizationInvariants

/-- Uniform symmetric quantizer with step size `Δ > 0` and integer level `q`. -/
def dequantize (delta : ℝ) (q : ℤ) : ℝ :=
  delta * (q : ℝ)

theorem dequantize_zero (delta : ℝ) :
    dequantize delta 0 = 0 := by
  unfold dequantize
  simp

theorem dequantize_neg (delta : ℝ) (q : ℤ) :
    dequantize delta (-q) = -dequantize delta q := by
  unfold dequantize
  push_cast
  ring

theorem symmetric_quant_grid_bound {delta x : ℝ} (hd : 0 < delta) {q : ℤ}
    (hround : |x / delta - (q : ℝ)| ≤ 1 / 2) :
    |x - dequantize delta q| ≤ delta / 2 := by
  unfold dequantize
  have heq : x - delta * (q : ℝ) = delta * (x / delta - (q : ℝ)) := by
    have hd_ne : delta ≠ 0 := ne_of_gt hd
    field_simp
  rw [heq, abs_mul, abs_of_pos hd]
  nlinarith

theorem int_bitwidth_levels_pos (b : ℕ) :
    0 < 2 ^ b :=
  pow_pos (by norm_num) b

end Stratum.Universal.DerivedToricActivationQuantizationInvariants
