-- WEFT:PROTECTED (hand-written; auto_upgrade must not overwrite)
import Mathlib

/-! ETH envelope c·exp(-S/2): positive, antitone in S, below ε once S ≥ 2 ln(c/ε). -/
namespace Weft.ETH

noncomputable def envelope (c S : ℝ) : ℝ := c * Real.exp (-S / 2)

theorem envelope_pos (c S : ℝ) (hc : 0 < c) : 0 < envelope c S := by
  unfold envelope; positivity

theorem envelope_antitone (c : ℝ) (hc : 0 ≤ c) {S T : ℝ} (h : S ≤ T) :
    envelope c T ≤ envelope c S := by
  unfold envelope
  apply mul_le_mul_of_nonneg_left _ hc
  apply Real.exp_le_exp.mpr; linarith

theorem envelope_small (c ε S : ℝ) (hc : 0 < c) (hε : 0 < ε) (hS : 2 * Real.log (c / ε) ≤ S) :
    envelope c S ≤ ε := by
  unfold envelope
  have h1 : Real.exp (-S / 2) ≤ Real.exp (-Real.log (c / ε)) :=
    Real.exp_le_exp.mpr (by linarith)
  rw [Real.exp_neg, Real.exp_log (by positivity)] at h1
  have : c * (c / ε)⁻¹ = ε := by field_simp
  calc c * Real.exp (-S / 2) ≤ c * (c / ε)⁻¹ := mul_le_mul_of_nonneg_left h1 hc.le
    _ = ε := this

end Weft.ETH
