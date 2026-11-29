-- WEFT:PROTECTED (hand-written; auto_upgrade must not overwrite)
import Mathlib

/-!
# Autonomous quantum absorption refrigerator: Carnot COP bound (Target #549)

Real-valued model.  Heat flows *into* the machine from the cold (`Jc`) and hot (`Jh`)
baths; `Ja = -(Jc + Jh)` is the (negative) flow into the ambient bath (energy balance).
The bound below is DERIVED from the second law (total entropy production ≥ 0);
it is not assumed.  Ordering `Tc < Ta < Th`, `Jc, Jh > 0`.
-/

namespace Weft.Refrigerator

/-- Entropy production rate of the three baths, with `Ja = -(Jc+Jh)`. -/
noncomputable def entropyProduction (Tc Ta Th Jc Jh : ℝ) : ℝ :=
  (Jc + Jh) / Ta - Jc / Tc - Jh / Th

/-- Second law ⇒ COP `Jc/Jh` is bounded by the Carnot value. -/
theorem cop_le_carnot (Tc Ta Th Jc Jh : ℝ)
    (hTc : 0 < Tc) (hca : Tc < Ta) (hah : Ta < Th) (hJh : 0 < Jh)
    (h2 : 0 ≤ entropyProduction Tc Ta Th Jc Jh) :
    Jc / Jh ≤ Tc * (Th - Ta) / (Th * (Ta - Tc)) := by
  have hTa : 0 < Ta := lt_trans hTc hca
  have hTh : 0 < Th := lt_trans hTa hah
  have hTaTc : 0 < Ta - Tc := sub_pos.mpr hca
  have e : entropyProduction Tc Ta Th Jc Jh * (Ta * Tc * Th)
      = (Jc + Jh) * Tc * Th - Jc * Ta * Th - Jh * Ta * Tc := by
    unfold entropyProduction; field_simp
  have hpos : 0 ≤ entropyProduction Tc Ta Th Jc Jh * (Ta * Tc * Th) :=
    mul_nonneg h2 (by positivity)
  rw [e] at hpos
  rw [div_le_div_iff₀ hJh (by positivity)]
  nlinarith [hpos]

/-- Cooling cannot occur when the entropy production budget is exhausted at `Jc = 0`. -/
theorem zero_cooling_allowed (Tc Ta Th Jh : ℝ)
    (hTa : 0 < Ta) (hah : Ta < Th) (hJh : 0 < Jh) :
    0 ≤ entropyProduction Tc Ta Th 0 Jh := by
  unfold entropyProduction
  have : 1 / Th < 1 / Ta := one_div_lt_one_div_of_lt hTa hah
  have h : 0 ≤ Jh * (1 / Ta - 1 / Th) := mul_nonneg hJh.le (by linarith)
  have e : (0 + Jh) / Ta - 0 / Tc - Jh / Th = Jh * (1 / Ta - 1 / Th) := by ring
  rw [e]; exact h

end Weft.Refrigerator
