-- WEFT:PROTECTED (hand-written; auto_upgrade must not overwrite)
import Mathlib

/-! AdS₃/CFT₂ Ryu–Takayanagi entropy S_RT(ℓ) = (c/3) log(ℓ/ε) and 1D holographic strong subadditivity. -/
namespace Weft.RyuTakayanagi

noncomputable def rtEntropy (c ε ℓ : ℝ) : ℝ := (c / 3) * Real.log (ℓ / ε)

theorem rt_entropy_nonneg (c ε ℓ : ℝ) (hc : 0 ≤ c) (hε : 0 < ε) (hℓ : ε ≤ ℓ) :
    0 ≤ rtEntropy c ε ℓ := by
  unfold rtEntropy
  have h1 : 1 ≤ ℓ / ε := (one_le_div hε).mpr hℓ
  exact mul_nonneg (by positivity) (Real.log_nonneg h1)

theorem rt_entropy_mono (c ε : ℝ) (hc : 0 ≤ c) (hε : 0 < ε) {ℓ₁ ℓ₂ : ℝ}
    (h1 : 0 < ℓ₁) (h12 : ℓ₁ ≤ ℓ₂) :
    rtEntropy c ε ℓ₁ ≤ rtEntropy c ε ℓ₂ := by
  unfold rtEntropy
  apply mul_le_mul_of_nonneg_left _ (by positivity)
  exact Real.log_le_log (div_pos h1 hε) (div_le_div_of_nonneg_right h12 hε.le)

theorem rt_strong_subadditivity_1d (c ε a b d : ℝ)
    (hc : 0 ≤ c) (hε : 0 < ε) (ha : 0 < a) (hb : 0 < b) (hd : 0 < d) :
    rtEntropy c ε (a + b + d) + rtEntropy c ε b ≤
      rtEntropy c ε (a + b) + rtEntropy c ε (b + d) := by
  unfold rtEntropy
  rw [← mul_add, ← mul_add]
  apply mul_le_mul_of_nonneg_left _ (by positivity)
  have h_abd : 0 < (a + b + d) / ε := by positivity
  have h_b : 0 < b / ε := by positivity
  have h_ab : 0 < (a + b) / ε := by positivity
  have h_bd : 0 < (b + d) / ε := by positivity
  rw [← Real.log_mul h_abd.ne' h_b.ne', ← Real.log_mul h_ab.ne' h_bd.ne']
  apply Real.log_le_log (mul_pos h_abd h_b)
  have hprod : ((a + b + d) * b) ≤ ((a + b) * (b + d)) := by nlinarith
  have heq1 : (a + b + d) / ε * (b / ε) = ((a + b + d) * b) / (ε * ε) := div_mul_div_comm _ _ _ _
  have heq2 : (a + b) / ε * ((b + d) / ε) = ((a + b) * (b + d)) / (ε * ε) := div_mul_div_comm _ _ _ _
  rw [heq1, heq2]
  exact div_le_div_of_nonneg_right hprod (by positivity)

end Weft.RyuTakayanagi
