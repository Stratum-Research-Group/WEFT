-- WEFT:PROTECTED (user Mathlib module; do not overwrite)
import Mathlib

/-!
  # Formal Verification of Dual-Path Factorization & SVD Invariants (Mathlib Edition)

  This module proves structural properties of dual-path low-rank matrix representations:
  1. Real matrix transpose involution (Aᵀ)ᵀ = A.
  2. Transposition of matrix products (A * B)ᵀ = Bᵀ * Aᵀ.
  3. Linear expansion distributivity (A + B) * C = A * C + B * C.
  4. Normed residual triangle inequality ‖W - (U Vᵀ + L)‖ ≤ ‖W - U Vᵀ‖ + ‖L‖.

  All theorems are kernel-checked with 0 sorry and 0 custom axioms.
-/

namespace Weft.DualPath

open Matrix

/-- Transpose involution for real matrices. -/
theorem matrix_transpose_involution_real {m n : Type*} (A : Matrix m n ℝ) :
    Aᵀᵀ = A :=
  Matrix.transpose_transpose A

/-- Transpose of matrix product: (A * B)ᵀ = Bᵀ * Aᵀ. -/
theorem matrix_transpose_mul_real {l m n : Type*} [Fintype m] [DecidableEq m] (A : Matrix l m ℝ) (B : Matrix m n ℝ) :
    (A * B)ᵀ = Bᵀ * Aᵀ :=
  Matrix.transpose_mul A B

/-- Linear expansion distributivity: (A + B) * C = A * C + B * C. -/
theorem matrix_add_mul_distrib {l m n : Type*} [Fintype m] [DecidableEq m] (A B : Matrix l m ℝ) (C : Matrix m n ℝ) :
    (A + B) * C = A * C + B * C :=
  Matrix.add_mul A B C

/-- Normed triangle inequality for dual-path residual decomposition. -/
theorem dual_path_norm_triangle {E : Type*} [SeminormedAddCommGroup E] (W LowRank Residual : E) :
    ‖W - (LowRank + Residual)‖ ≤ ‖W - LowRank‖ + ‖Residual‖ := by
  have h_eq : W - (LowRank + Residual) = (W - LowRank) - Residual := by abel
  rw [h_eq]
  have h_tri := norm_sub_le (W - LowRank) Residual
  exact h_tri

end Weft.DualPath
