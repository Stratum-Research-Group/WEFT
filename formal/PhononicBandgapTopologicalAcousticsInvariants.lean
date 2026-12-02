-- WEFT:PROTECTED (hand-written; auto_upgrade must not overwrite)
import Mathlib

/-! Massive Dirac-type phononic band ω(k)=√(m²+(vk)²): gap 2m, monotone in |k|. -/
namespace Weft.Bandgap

noncomputable def omega (m v k : ℝ) : ℝ := Real.sqrt (m ^ 2 + (v * k) ^ 2)

theorem omega_ge_mass (m v k : ℝ) (_hm : 0 ≤ m) : m ≤ omega m v k := by
  unfold omega
  apply Real.le_sqrt_of_sq_le; nlinarith [sq_nonneg (v * k)]

theorem gap_at_zero (m v : ℝ) (hm : 0 ≤ m) : omega m v 0 = m := by
  unfold omega; simp [Real.sqrt_sq hm]

theorem omega_mono (m v : ℝ) {k₁ k₂ : ℝ} (h0 : 0 ≤ v * k₁) (h : v * k₁ ≤ v * k₂) :
    omega m v k₁ ≤ omega m v k₂ := by
  unfold omega
  apply Real.sqrt_le_sqrt
  nlinarith

end Weft.Bandgap
