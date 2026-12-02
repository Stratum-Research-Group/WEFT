-- WEFT:PROTECTED (user Mathlib module; do not overwrite)
import Mathlib

/-!
  # Formal Verification of Bitboard & Ternary Quantization Invariants (Mathlib Edition)

  This module proves discrete bitboard and ternary representation invariants in Mathlib:
  1. Ternary code magnitude bound in ℝ: t ∈ {-1, 0, 1} implies |t| ≤ 1.
  2. Clamping / saturation within symmetric thresholds [-M, M].
  3. Preservation of scale factors under bounded ternary vectors.
  4. Real-valued information capacity non-negativity: log(3) > log(2).

  All theorems are kernel-checked with 0 sorry and 0 custom axioms.
-/

namespace Weft.Bitboard

/-- Ternary code magnitude bound in ℝ: if t ∈ {-1, 0, 1}, then |t| ≤ 1. -/
theorem ternary_abs_le_one (t : ℝ) (h : t = -1 ∨ t = 0 ∨ t = 1) :
    |t| ≤ 1 := by
  rcases h with rfl | rfl | rfl
  · simp
  · simp
  · simp

/-- Clamping / saturation within symmetric threshold [-M, M]: if |x| ≤ M, then -M ≤ x ∧ x ≤ M. -/
theorem clamp_symmetric_bounds (x M : ℝ) (h : |x| ≤ M) :
    -M ≤ x ∧ x ≤ M := by
  exact abs_le.mp h

/-- Scaling preservation: if |x| ≤ 1, then |s * x| ≤ |s| for any real scale factor s. -/
theorem scaled_ternary_bound (s x : ℝ) (hx : |x| ≤ 1) :
    |s * x| ≤ |s| := by
  rw [abs_mul]
  have h_mul := mul_le_mul_of_nonneg_left hx (abs_nonneg s)
  simpa using h_mul

/-- Information entropy upper bound non-negativity: log(3) - log(2) > 0. -/
theorem log3_gt_log2 :
    Real.log 2 < Real.log 3 := by
  have h2 : (0 : ℝ) < 2 := by norm_num
  have h23 : (2 : ℝ) < 3 := by norm_num
  exact Real.log_lt_log h2 h23

/-- Exact bipolar decoding map for packed bitboard booleans: true ↦ +1, false ↦ -1. -/
def bipolar (b : Bool) : ℝ := if b then 1 else -1

/-- XNOR gate over packed booleans: true iff inputs match. -/
def xnor_bool (a b : Bool) : Bool := (a == b)

/-- Algebraic equivalence between bipolar multiplication and XNOR decoding. -/
theorem bipolar_mul_eq_xnor (a b : Bool) :
    bipolar a * bipolar b = bipolar (xnor_bool a b) := by
  cases a <;> cases b <;> norm_num [bipolar, xnor_bool]

/-- Unit-norm property of bipolar codewords. -/
theorem bipolar_sq_eq_one (b : Bool) :
    (bipolar b) ^ 2 = 1 := by
  cases b <;> norm_num [bipolar]

end Weft.Bitboard
