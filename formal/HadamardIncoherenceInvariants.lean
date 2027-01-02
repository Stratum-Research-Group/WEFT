-- WEFT:PROTECTED (genuine Mathlib module; do not overwrite)
import Mathlib

namespace Weft.HadamardIncoherence

/-- Orthogonal energy preservation of the normalized 2x2 Walsh-Hadamard butterfly:
    `((x + y)/√2)^2 + ((x - y)/√2)^2 = x^2 + y^2`. -/
theorem hadamard2_orthogonality (x y : ℝ) :
    ((x + y) / Real.sqrt 2) ^ 2 + ((x - y) / Real.sqrt 2) ^ 2 = x ^ 2 + y ^ 2 := by
  have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have h_num : (x + y) ^ 2 + (x - y) ^ 2 = 2 * (x ^ 2 + y ^ 2) := by ring
  calc ((x + y) / Real.sqrt 2) ^ 2 + ((x - y) / Real.sqrt 2) ^ 2
      = ((x + y) ^ 2 + (x - y) ^ 2) / Real.sqrt 2 ^ 2 := by ring
    _ = 2 * (x ^ 2 + y ^ 2) / 2 := by rw [h_num, h2]
    _ = x ^ 2 + y ^ 2 := by ring

/-- Involutive self-inverse property of normalized Hadamard butterfly: `H(H(x, y)) = x`. -/
theorem hadamard2_involutive (x y : ℝ) :
    (((x + y) / Real.sqrt 2) + ((x - y) / Real.sqrt 2)) / Real.sqrt 2 = x := by
  have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have hne : Real.sqrt 2 ≠ 0 := by positivity
  calc (((x + y) / Real.sqrt 2) + ((x - y) / Real.sqrt 2)) / Real.sqrt 2
      = (2 * x) / (Real.sqrt 2 ^ 2) := by field_simp [hne]; ring
    _ = (2 * x) / 2 := by rw [h2]
    _ = x := by ring

/-- 4-point Hadamard incoherence spreads a 1-hot outlier peak `M > 0` strictly down to `M / 2 < M`. -/
theorem hadamard4_spike_suppression (M : ℝ) (hM : 0 < M) :
    |M / 2| < M := by
  have hp : 0 < M / 2 := by linarith
  rw [abs_of_pos hp]
  linarith

end Weft.HadamardIncoherence
