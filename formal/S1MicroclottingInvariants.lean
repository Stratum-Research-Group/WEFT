import Mathlib

/-!
  # Formal Verification of S1MicroclottingInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Microvascular fibrin-platelet microclotting & Poiseuille lumen occlusion:
  effective lumen radius `r_eff = max 0 (r₀ - δ_clot)`,
  quartic flow-rate drop `(r_eff / r₀)⁴`, and fibrinolytic restoration bounds.
-/

namespace Stratum.Universal.S1MicroclottingInvariants

/-- Effective patent lumen radius `max 0 (r₀ - clotThickness)`. -/
def effectiveLumenRadius (r0 clotThickness : ℝ) : ℝ :=
  max 0 (r0 - clotThickness)

/-- Fractional Poiseuille flow preservation `(r_eff / r₀) ^ 4`. -/
noncomputable def patentFlowFraction (r0 clotThickness : ℝ) : ℝ :=
  (effectiveLumenRadius r0 clotThickness / r0) ^ 4

theorem effectiveLumenRadius_nonneg (r0 clotThickness : ℝ) :
    0 ≤ effectiveLumenRadius r0 clotThickness :=
  le_max_left 0 _

theorem effectiveLumenRadius_le_baseline {r0 clotThickness : ℝ} (hr : 0 ≤ r0) (hc : 0 ≤ clotThickness) :
    effectiveLumenRadius r0 clotThickness ≤ r0 := by
  unfold effectiveLumenRadius
  exact max_le hr (by linarith)

theorem patentFlowFraction_le_one {r0 clotThickness : ℝ} (hr : 0 < r0) (hc : 0 ≤ clotThickness) :
    patentFlowFraction r0 clotThickness ≤ 1 := by
  unfold patentFlowFraction
  have h1 : 0 ≤ effectiveLumenRadius r0 clotThickness / r0 :=
    div_nonneg (effectiveLumenRadius_nonneg r0 clotThickness) (le_of_lt hr)
  have h2 : effectiveLumenRadius r0 clotThickness / r0 ≤ 1 :=
    (div_le_one hr).mpr (effectiveLumenRadius_le_baseline (le_of_lt hr) hc)
  exact pow_le_one₀ h1 h2

theorem complete_occlusion_zero_flow {r0 clotThickness : ℝ} (hr : r0 ≠ 0) (h : r0 ≤ clotThickness) :
    patentFlowFraction r0 clotThickness = 0 := by
  unfold patentFlowFraction effectiveLumenRadius
  rw [max_eq_left (sub_nonpos.mpr h), zero_div]
  norm_num

end Stratum.Universal.S1MicroclottingInvariants
