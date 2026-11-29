-- WEFT:PROTECTED (hand-written; auto_upgrade must not overwrite)
import Mathlib

/-! AdS/CFT Breitenlohner–Freedman bound -(d/2)² ≤ m²L² and Δ₊, Δ₋ scaling identities. -/
namespace Weft.AdSCFT

noncomputable def deltaPlus (d m2L2 : ℝ) : ℝ := d / 2 + Real.sqrt ((d / 2) ^ 2 + m2L2)
noncomputable def deltaMinus (d m2L2 : ℝ) : ℝ := d / 2 - Real.sqrt ((d / 2) ^ 2 + m2L2)

theorem bf_radicand_nonneg (d m2L2 : ℝ) (hbf : -(d / 2) ^ 2 ≤ m2L2) :
    0 ≤ (d / 2) ^ 2 + m2L2 := by linarith

theorem delta_plus_ge_half_dim (d m2L2 : ℝ) :
    d / 2 ≤ deltaPlus d m2L2 := by
  unfold deltaPlus
  linarith [Real.sqrt_nonneg ((d / 2) ^ 2 + m2L2)]

theorem conjugate_dimensions_sum (d m2L2 : ℝ) :
    deltaPlus d m2L2 + deltaMinus d m2L2 = d := by
  unfold deltaPlus deltaMinus; ring

theorem mass_dimension_product (d m2L2 : ℝ) (hbf : -(d / 2) ^ 2 ≤ m2L2) :
    deltaPlus d m2L2 * deltaMinus d m2L2 = -m2L2 := by
  unfold deltaPlus deltaMinus
  have hrad : 0 ≤ (d / 2) ^ 2 + m2L2 := by linarith
  have hsq : Real.sqrt ((d / 2) ^ 2 + m2L2) ^ 2 = (d / 2) ^ 2 + m2L2 := Real.sq_sqrt hrad
  nlinarith

end Weft.AdSCFT
