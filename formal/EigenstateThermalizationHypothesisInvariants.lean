-- WEFT:PROTECTED (hand-written; auto_upgrade must not overwrite)
import Mathlib

/-!
Eigenstate Thermalization Hypothesis (ETH) envelope `c * exp(-S / 2)`:
positive, antitone in microcanonical entropy `S`, and below `ε` once `S ≥ 2 * ln(c / ε)`.
Note: `Weft.ETH` refers to the quantum statistical mechanics Eigenstate Thermalization
Hypothesis, distinct from the complexity-theoretic Exponential Time Hypothesis
(see `0.LeanMathlibs_proofed/openai-math/378_The_Exponential_Time_Hypothesis_is_False`).
-/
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
