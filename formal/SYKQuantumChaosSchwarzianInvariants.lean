-- WEFT:PROTECTED (hand-written; auto_upgrade must not overwrite)
import Mathlib

/-! SYK / Schwarzian chaos: λ_L = 2π/β saturates the MSS bound λ_L ≤ 2π T. -/
namespace Weft.SYK

noncomputable def lyapunov (β : ℝ) : ℝ := 2 * Real.pi / β

theorem mss_bound (β : ℝ) (_hβ : 0 < β) : lyapunov β ≤ 2 * Real.pi * (1 / β) := by
  unfold lyapunov; rw [mul_one_div]

theorem lyapunov_pos (β : ℝ) (hβ : 0 < β) : 0 < lyapunov β := by
  unfold lyapunov; positivity

theorem lyapunov_antitone {β₁ β₂ : ℝ} (h1 : 0 < β₁) (h : β₁ ≤ β₂) :
    lyapunov β₂ ≤ lyapunov β₁ := by
  unfold lyapunov
  exact div_le_div_of_nonneg_left (by positivity) h1 h

end Weft.SYK
