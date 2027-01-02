import Mathlib

/-!
  # Formal Verification of PericyteNoReflowInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Capillary pericyte constriction & post-ischemic no-reflow phenomenon:
  Poiseuille capillary resistance `R_cap ∝ 1 / r⁴`, pericyte rigor constriction
  `r_constrict < r_baseline`, and microvascular perfusion drop bounds.
-/

namespace Stratum.Universal.PericyteNoReflowInvariants

/-- Capillary Poiseuille hydraulic resistance `R = k / r^4` for lumen radius `r > 0`. -/
noncomputable def capillaryResistance (k r : ℝ) : ℝ :=
  k / r ^ 4

/-- Capillary blood flow `Q = ΔP / R`. -/
noncomputable def capillaryFlow (deltaP k r : ℝ) : ℝ :=
  deltaP / capillaryResistance k r

theorem capillaryResistance_pos {k r : ℝ} (hk : 0 < k) (hr : 0 < r) :
    0 < capillaryResistance k r := by
  unfold capillaryResistance
  exact div_pos hk (pow_pos hr 4)

theorem pericyte_constriction_amplifies_resistance {k rConstrict rBase : ℝ}
    (hk : 0 ≤ k) (hc : 0 < rConstrict) (hle : rConstrict ≤ rBase) :
    capillaryResistance k rBase ≤ capillaryResistance k rConstrict := by
  unfold capillaryResistance
  apply div_le_div_of_nonneg_left hk (pow_pos hc 4)
  exact pow_le_pow_left₀ (le_of_lt hc) hle 4

theorem no_reflow_reduces_capillary_flow {deltaP k rConstrict rBase : ℝ}
    (hp : 0 ≤ deltaP) (hk : 0 < k) (hc : 0 < rConstrict) (hle : rConstrict ≤ rBase) :
    capillaryFlow deltaP k rConstrict ≤ capillaryFlow deltaP k rBase := by
  unfold capillaryFlow
  exact div_le_div_of_nonneg_left hp (capillaryResistance_pos hk (lt_of_lt_of_le hc hle))
    (pericyte_constriction_amplifies_resistance (le_of_lt hk) hc hle)

theorem half_radius_sixteen_fold_resistance {k r : ℝ} (hr : r ≠ 0) :
    capillaryResistance k (r / 2) = 16 * capillaryResistance k r := by
  unfold capillaryResistance
  field_simp
  ring

end Stratum.Universal.PericyteNoReflowInvariants
