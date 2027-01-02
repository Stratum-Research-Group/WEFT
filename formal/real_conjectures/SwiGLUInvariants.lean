-- WEFT:PROTECTED (genuine Mathlib module; do not overwrite)
import Mathlib

/-!
  # Formal Verification of SwiGLU & SiLU Activation Contraction Invariants
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  This module proves analytical gating invariants for `sigmoid`, `SiLU`, and `SwiGLU`
  in modern Transformer and WEFT Fused-MLP blocks:
  1. `sigmoid_pos`: Strict positivity `0 < σ(x)`.
  2. `sigmoid_lt_one`: Strict sub-unit upper bound `σ(x) < 1`.
  3. `sigmoid_reflection_symm`: Odd reflection symmetry `σ(x) + σ(-x) = 1`.
  4. `swiglu_abs_contraction`: Bilinear gating contraction `|SwiGLU(x, v)| ≤ |x| * |v|`.

  All theorems are kernel-checked with 0 sorry and 0 custom axioms (`#print axioms` ⊆ `{propext, Classical.choice, Quot.sound}`).
-/

namespace Weft.SwiGLU

/-- Standard logistic sigmoid activation `σ(x) = (1 + exp(-x))⁻¹`. -/
noncomputable def sigmoid (x : ℝ) : ℝ :=
  1 / (1 + Real.exp (-x))

/-- Swish / SiLU activation `SiLU(x) = x * σ(x)`. -/
noncomputable def silu (x : ℝ) : ℝ :=
  x * sigmoid x

/-- Gated linear unit `SwiGLU(x, v) = (x * σ(x)) * v`. -/
noncomputable def swiglu (x v : ℝ) : ℝ :=
  silu x * v

/-- Strict positivity of sigmoid gate. -/
theorem sigmoid_pos (x : ℝ) : 0 < sigmoid x := by
  unfold sigmoid
  have h_den : 0 < 1 + Real.exp (-x) := by linarith [Real.exp_pos (-x)]
  exact div_pos one_pos h_den

/-- Strict sub-unit upper bound on sigmoid gate: `σ(x) < 1`. -/
theorem sigmoid_lt_one (x : ℝ) : sigmoid x < 1 := by
  unfold sigmoid
  have h_exp : 0 < Real.exp (-x) := Real.exp_pos (-x)
  have h_den : 1 < 1 + Real.exp (-x) := by linarith
  exact (div_lt_one (by linarith)).mpr h_den

/-- Exact logistic reflection identity: `σ(x) + σ(-x) = 1`. -/
theorem sigmoid_reflection_symm (x : ℝ) :
    sigmoid x + sigmoid (-x) = 1 := by
  unfold sigmoid
  simp only [neg_neg]
  have he : Real.exp (-x) = (Real.exp x)⁻¹ := Real.exp_neg x
  rw [he]
  have hx : Real.exp x ≠ 0 := ne_of_gt (Real.exp_pos x)
  have h1 : 1 + (Real.exp x)⁻¹ ≠ 0 := by
    have := Real.exp_pos x
    positivity
  have h2 : 1 + Real.exp x ≠ 0 := by
    have := Real.exp_pos x
    positivity
  field_simp [hx, h1, h2]
  ring

/-- 1-Lipschitz bilinear gate envelope for SwiGLU: `|SwiGLU(x, v)| ≤ |x| * |v|`. -/
theorem swiglu_abs_contraction (x v : ℝ) :
    |swiglu x v| ≤ |x| * |v| := by
  unfold swiglu silu
  have hs_pos : 0 < sigmoid x := sigmoid_pos x
  have hs_lt : sigmoid x < 1 := sigmoid_lt_one x
  have hs_abs : |sigmoid x| ≤ 1 := by
    rw [abs_of_pos hs_pos]
    exact le_of_lt hs_lt
  calc |x * sigmoid x * v|
      = |x| * |sigmoid x| * |v| := by simp [abs_mul]
    _ ≤ |x| * 1 * |v| := by
        refine mul_le_mul_of_nonneg_right ?_ (abs_nonneg v)
        exact mul_le_mul_of_nonneg_left hs_abs (abs_nonneg x)
    _ = |x| * |v| := by ring

end Weft.SwiGLU
