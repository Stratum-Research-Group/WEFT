-- WEFT:PROTECTED (hand-written; auto_upgrade must not overwrite)
import Mathlib

/-! g²(0)=γ²/(4χ²+γ²+8E²): sub-Poissonian (≤1), strictly <1 if χ≠0, antitone in drive. -/
namespace Weft.Blockade

noncomputable def g2 (χ γ E : ℝ) : ℝ := γ ^ 2 / (4 * χ ^ 2 + γ ^ 2 + 8 * E ^ 2)

theorem g2_le_one (χ γ E : ℝ) (hγ : γ ≠ 0) : g2 χ γ E ≤ 1 := by
  unfold g2
  have : 0 < γ ^ 2 := by positivity
  rw [div_le_one (by positivity)]; nlinarith [sq_nonneg χ, sq_nonneg E]

theorem g2_lt_one (χ γ E : ℝ) (hγ : γ ≠ 0) (hχ : χ ≠ 0) : g2 χ γ E < 1 := by
  unfold g2
  have : 0 < γ ^ 2 := by positivity
  have : 0 < χ ^ 2 := by positivity
  rw [div_lt_one (by positivity)]; nlinarith [sq_nonneg E]

theorem g2_pos (χ γ E : ℝ) (hγ : γ ≠ 0) : 0 < g2 χ γ E := by
  unfold g2
  have : 0 < γ ^ 2 := by positivity
  positivity

theorem g2_antitone (χ γ : ℝ) (hγ : γ ≠ 0) {E F : ℝ} (hE : 0 ≤ E) (h : E ≤ F) :
    g2 χ γ F ≤ g2 χ γ E := by
  unfold g2
  have : 0 < γ ^ 2 := by positivity
  apply div_le_div_of_nonneg_left this.le (by positivity); nlinarith

end Weft.Blockade
