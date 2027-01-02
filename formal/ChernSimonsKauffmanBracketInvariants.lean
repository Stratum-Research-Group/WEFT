-- WEFT:PROTECTED (hand-written; auto_upgrade must not overwrite)
import Mathlib

/-! Kauffman bracket identities: loop value δ = -A²-A⁻², Reidemeister I factor -A³,
Reidemeister II cup-cap coefficient vanishes. -/
namespace Weft.Kauffman

noncomputable def delta (A : ℝ) : ℝ := -A ^ 2 - A⁻¹ ^ 2

theorem r1_kink (A : ℝ) (hA : A ≠ 0) : A * delta A + A⁻¹ = -A ^ 3 := by
  unfold delta; field_simp; ring

theorem r2_cupcap_vanishes (A : ℝ) (_hA : A ≠ 0) : A ^ 2 + A⁻¹ ^ 2 + delta A = 0 := by
  unfold delta; ring

theorem r2_identity_coeff (A : ℝ) (hA : A ≠ 0) : A * A⁻¹ = 1 := mul_inv_cancel₀ hA

theorem delta_neg (A : ℝ) (hA : A ≠ 0) : delta A < 0 := by
  unfold delta
  have : 0 < A ^ 2 := by positivity
  have : 0 ≤ A⁻¹ ^ 2 := sq_nonneg _
  linarith

end Weft.Kauffman
