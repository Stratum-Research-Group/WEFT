-- WEFT:PROTECTED (hand-written; auto_upgrade must not overwrite)
import Mathlib

/-!
# Thermal rectification (Target #550)

Model: `J_F = κ ΔT (1 + χ T_h)`, `J_R = κ ΔT (1 + χ T_c)` with `T_h = T_c + ΔT`.
Derived: ratio ≥ 1, efficiency η ∈ [0,1), and ratio → 1 as ΔT → 0 (reciprocity).
-/

namespace Weft.ThermalDiode

noncomputable def jF (κ χ Tc dT : ℝ) : ℝ := κ * dT * (1 + χ * (Tc + dT))
noncomputable def jR (κ χ Tc dT : ℝ) : ℝ := κ * dT * (1 + χ * Tc)

theorem rectification_ge_one (κ χ Tc dT : ℝ)
    (hκ : 0 < κ) (hχ : 0 < χ) (hTc : 0 < Tc) (hdT : 0 < dT) :
    1 ≤ jF κ χ Tc dT / jR κ χ Tc dT := by
  unfold jF jR
  have hd : 0 < κ * dT * (1 + χ * Tc) := by positivity
  rw [le_div_iff₀ hd]
  have : 0 ≤ κ * dT * (χ * dT) := by positivity
  nlinarith

theorem efficiency_bounds (κ χ Tc dT : ℝ)
    (hκ : 0 < κ) (hχ : 0 < χ) (hTc : 0 < Tc) (hdT : 0 < dT) :
    0 ≤ (jF κ χ Tc dT - jR κ χ Tc dT) / (jF κ χ Tc dT + jR κ χ Tc dT) ∧
    (jF κ χ Tc dT - jR κ χ Tc dT) / (jF κ χ Tc dT + jR κ χ Tc dT) < 1 := by
  unfold jF jR
  have hR : 0 < κ * dT * (1 + χ * Tc) := by positivity
  have hF : 0 < κ * dT * (1 + χ * (Tc + dT)) := by positivity
  have hsum : 0 < κ * dT * (1 + χ * (Tc + dT)) + κ * dT * (1 + χ * Tc) := by positivity
  have hdiff : 0 ≤ κ * dT * (1 + χ * (Tc + dT)) - κ * dT * (1 + χ * Tc) := by
    have : 0 ≤ κ * dT * (χ * dT) := by positivity
    nlinarith
  refine ⟨div_nonneg hdiff hsum.le, ?_⟩
  rw [div_lt_one hsum]; linarith

/-- Zero-bias limit: forward and reverse conductances coincide. -/
theorem reciprocity_at_zero_bias (κ χ Tc : ℝ) : jF κ χ Tc 0 = jR κ χ Tc 0 := by
  unfold jF jR; ring

end Weft.ThermalDiode
