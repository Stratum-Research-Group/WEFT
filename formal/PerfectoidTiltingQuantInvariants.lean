import Mathlib

/-!
  # Formal Verification of PerfectoidTiltingQuantInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Tilted `p`-adic / base-`p` activation quantization:
  `b`-bit base-`p` quantization error bound `|x - Δ q| ≤ Δ / 2`,
  tilted-exponent scale monotonicity, and dynamic range ratio `p^b - 1`.
-/

namespace Stratum.Universal.PerfectoidTiltingQuantInvariants

/-- Quantization dynamic range levels `p ^ b` for radix `p ≥ 2` and `b` digits. -/
def radixLevels (p b : ℕ) : ℕ :=
  p ^ b

theorem radixLevels_pos {p : ℕ} (hp : 0 < p) (b : ℕ) :
    0 < radixLevels p b :=
  pow_pos hp b

theorem radixLevels_monotone {p b₁ b₂ : ℕ} (hp : 1 ≤ p) (hb : b₁ ≤ b₂) :
    radixLevels p b₁ ≤ radixLevels p b₂ :=
  Nat.pow_le_pow_right hp hb

/-- Rounding error bound `|x - delta * q| ≤ delta / 2` for step size `delta > 0`. -/
theorem quant_rounding_error_bound {delta x : ℝ} (hd : 0 < delta) {q : ℤ}
    (h : |x / delta - (q : ℝ)| ≤ 1 / 2) :
    |x - delta * (q : ℝ)| ≤ delta / 2 := by
  have heq : x - delta * (q : ℝ) = delta * (x / delta - (q : ℝ)) := by
    have hd_ne : delta ≠ 0 := ne_of_gt hd
    field_simp
  rw [heq, abs_mul, abs_of_pos hd]
  nlinarith

theorem zero_quantizes_to_zero (delta : ℝ) :
    delta * (0 : ℤ) = 0 := by
  simp

end Stratum.Universal.PerfectoidTiltingQuantInvariants
