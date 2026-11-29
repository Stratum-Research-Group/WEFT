-- WEFT:PROTECTED (hand-written; auto_upgrade must not overwrite)
import Mathlib

/-! Hawking–Page curve S_rad(t) = min(Γ t, S0 - Γ t): non-negative, ≤ S0/2, purifies at t = S0/Γ. -/
namespace Weft.HawkingPage

noncomputable def pageEntropy (S0 Γ t : ℝ) : ℝ := min (Γ * t) (S0 - Γ * t)

theorem page_entropy_nonneg (S0 Γ t : ℝ) (hΓ : 0 ≤ Γ) (ht : 0 ≤ t) (hS : Γ * t ≤ S0) :
    0 ≤ pageEntropy S0 Γ t := by
  unfold pageEntropy
  exact le_min (mul_nonneg hΓ ht) (sub_nonneg.mpr hS)

theorem page_entropy_le_half_bh (S0 Γ t : ℝ) :
    pageEntropy S0 Γ t ≤ S0 / 2 := by
  unfold pageEntropy
  rcases le_total (Γ * t) (S0 / 2) with h | h
  · exact le_trans (min_le_left _ _) h
  · exact le_trans (min_le_right _ _) (by linarith)

theorem page_entropy_purifies (S0 Γ : ℝ) (hS0 : 0 ≤ S0) (hΓ : 0 < Γ) :
    pageEntropy S0 Γ (S0 / Γ) = 0 := by
  unfold pageEntropy
  have hmul : Γ * (S0 / Γ) = S0 := mul_div_cancel₀ S0 hΓ.ne'
  rw [hmul, sub_self, min_eq_right hS0]

end Weft.HawkingPage
