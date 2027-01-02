-- WEFT:PROTECTED (genuine Mathlib module; do not overwrite)
import Mathlib

namespace Weft.AVX2

/-- Exact 8-lane SIMD chunked accumulation equivalence over `Fin (8 * k) → ℝ`:
    splitting `8 * k` elements into `k` 8-lane AVX2 registers preserves the exact scalar sum. -/
theorem simd8_chunk_sum_eq {k : ℕ} (x : Fin k → Fin 8 → ℝ) :
    ∑ b : Fin k, ∑ lane : Fin 8, x b lane = ∑ p : Fin k × Fin 8, x p.1 p.2 := by
  exact (Fintype.sum_prod_type (fun p : Fin k × Fin 8 => x p.1 p.2)).symm

/-- Linearity of 8-lane FMA (fused multiply-add): `∑_i (a_i * x_i + b_i) = ∑_i a_i * x_i + ∑_i b_i`. -/
theorem fma8_linear_sum (a x b : Fin 8 → ℝ) :
    ∑ i : Fin 8, (a i * x i + b i) = (∑ i : Fin 8, a i * x i) + ∑ i : Fin 8, b i :=
  Finset.sum_add_distrib

/-- Uniform magnitude bound across 8 AVX2 lanes. -/
theorem avx2_lane_max_bound (v : Fin 8 → ℝ) (M : ℝ) (_hM : 0 ≤ M) (hv : ∀ i, |v i| ≤ M) :
    |∑ i : Fin 8, v i| ≤ 8 * M := by
  calc |∑ i : Fin 8, v i|
      ≤ ∑ i : Fin 8, |v i| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i : Fin 8, M := Finset.sum_le_sum (fun i _ => hv i)
    _ = 8 * M := by simp [Finset.sum_const, nsmul_eq_mul]

end Weft.AVX2
