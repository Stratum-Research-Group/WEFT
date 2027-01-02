-- WEFT:PROTECTED (user Mathlib module; do not overwrite)
import Mathlib

/-!
  # Formal Verification of LittleBit-2 Joint-ITQ Invariants (Mathlib Edition)

  This module provides Lean 4 Mathlib kernel-verified mathematical proofs for:
  1. Monotonicity of Discrete Spectral Truncation Error under power-law decay.
  2. Frobenius inner product symmetry across projection operators.
  3. Dual-path projection alignment bounded by Cauchy-Schwarz inequality.
  4. Monotonicity of cumulative captured energy.

  All theorems are kernel-checked with 0 sorry and 0 custom axioms.
-/

namespace Weft.LittleBit

open Matrix InnerProductSpace

-- Definition: Power-law singular value energy term (scaled by integral factor C)
def singular_energy (C : ℕ) (k : ℕ) : ℕ :=
  if k = 0 then 0 else (C * C) / (k * k)

-- Natural number compatibility
theorem spectral_truncation_monotonic (C r : ℕ) (h_r : r > 0) :
    (C * C) / ((r + 1) * (r + 1)) ≤ (C * C) / (r * r) := by
  have h_le : r * r ≤ (r + 1) * (r + 1) := by
    have h1 : r ≤ r + 1 := Nat.le_succ r
    exact Nat.mul_le_mul h1 h1
  have h_pos : r * r > 0 := Nat.mul_pos h_r h_r
  exact Nat.div_le_div_left h_le h_pos

-- Real-valued continuous power-law spectral truncation error decay
theorem power_law_rank_decay_mono (r : ℝ) (hr : 0 ≤ r) :
    r ^ 2 ≤ (r + 1) ^ 2 := by
  nlinarith

theorem spectral_truncation_monotonic_real (C r : ℝ) (hC : 0 ≤ C) (hr : 0 < r) :
    C / (r + 1) ^ 2 ≤ C / r ^ 2 := by
  have _hr1 : 0 < r + 1 := by linarith
  have h_le : r ^ 2 ≤ (r + 1) ^ 2 := by nlinarith
  have h_pos : 0 < r ^ 2 := by positivity
  exact div_le_div_of_nonneg_left hC h_pos h_le

-- Cumulative Captured Energy up to rank r
def cumulative_captured_energy (C : ℕ) : ℕ → ℕ
  | 0 => 0
  | r + 1 => cumulative_captured_energy C r + singular_energy C (r + 1)

theorem captured_energy_monotonic (C r : ℕ) :
    cumulative_captured_energy C r ≤ cumulative_captured_energy C (r + 1) := by
  dsimp [cumulative_captured_energy]
  exact Nat.le_add_right (cumulative_captured_energy C r) (singular_energy C (r + 1))

-- Real inner product symmetry for projection matrices
theorem inner_product_symm_real {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (u v : E) :
    @inner ℝ E _ u v = @inner ℝ E _ v u :=
  (real_inner_comm u v).symm

-- Dual-path alignment Cauchy-Schwarz bound
theorem dual_path_cauchy_schwarz {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (u v : E) :
    @inner ℝ E _ u v ≤ ‖u‖ * ‖v‖ :=
  real_inner_le_norm u v

-- Real-valued least-squares projection & residual contraction invariants (backing FIX 15)
theorem ls_projection_residual_contraction (w_norm_sq b_norm_sq wb : ℝ) (hb : 0 < b_norm_sq) :
    w_norm_sq - 2 * (wb / b_norm_sq) * wb + (wb / b_norm_sq) ^ 2 * b_norm_sq =
      w_norm_sq - wb ^ 2 / b_norm_sq := by
  have hne : b_norm_sq ≠ 0 := ne_of_gt hb
  field_simp [hne]
  ring

theorem ls_projection_error_le_orig (w_norm_sq b_norm_sq wb : ℝ) (hb : 0 < b_norm_sq) :
    w_norm_sq - wb ^ 2 / b_norm_sq ≤ w_norm_sq := by
  have h_nonneg : 0 ≤ wb ^ 2 / b_norm_sq := div_nonneg (sq_nonneg wb) (le_of_lt hb)
  linarith

theorem ls_projection_norm_noninflation (w_norm_sq b_norm_sq wb : ℝ)
    (hb : 0 < b_norm_sq) (h_cs : wb ^ 2 ≤ w_norm_sq * b_norm_sq) :
    (wb / b_norm_sq) ^ 2 * b_norm_sq ≤ w_norm_sq := by
  have hne : b_norm_sq ≠ 0 := ne_of_gt hb
  have h_eq : (wb / b_norm_sq) ^ 2 * b_norm_sq = wb ^ 2 / b_norm_sq := by
    field_simp [hne]
  rw [h_eq]
  exact (div_le_iff₀ hb).mpr h_cs

end Weft.LittleBit
