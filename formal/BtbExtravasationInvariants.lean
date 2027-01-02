import Mathlib

/-!
  # Formal Verification of BtbExtravasationInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Blood-tumor barrier (BTB) vascular extravasation, enhanced permeability and
  retention (EPR) flux, and interstitial fluid pressure (IFP) gradient bounds.
-/

namespace Stratum.Universal.BtbExtravasationInvariants

/-- Tumor microvascular extravasation parameters. -/
structure TumorVesselParams where
  permeability : ℝ
  surfaceArea : ℝ
  vascularPressure : ℝ
  interstitialPressure : ℝ
  perm_nonneg : 0 ≤ permeability
  area_nonneg : 0 ≤ surfaceArea

/-- Transvascular solute flux driven by pressure and concentration difference. -/
def extravasationFlux (p : TumorVesselParams) (cPlasma cTumor : ℝ) : ℝ :=
  p.permeability * p.surfaceArea * (cPlasma - cTumor)

/-- Net microvascular hydrostatic driving pressure `P_v - P_i`. -/
def hydrostaticGradient (p : TumorVesselParams) : ℝ :=
  p.vascularPressure - p.interstitialPressure

theorem extravasationFlux_nonneg_when_hyperintense (p : TumorVesselParams)
    {cPlasma cTumor : ℝ} (hc : cTumor ≤ cPlasma) :
    0 ≤ extravasationFlux p cPlasma cTumor := by
  unfold extravasationFlux
  exact mul_nonneg (mul_nonneg p.perm_nonneg p.area_nonneg) (sub_nonneg.mpr hc)

theorem high_interstitial_pressure_reduces_gradient (perm area pv pi₁ pi₂ : ℝ)
    (hp : 0 ≤ perm) (ha : 0 ≤ area) (hpi : pi₁ ≤ pi₂) :
    hydrostaticGradient ⟨perm, area, pv, pi₂, hp, ha⟩ ≤
      hydrostaticGradient ⟨perm, area, pv, pi₁, hp, ha⟩ := by
  unfold hydrostaticGradient
  dsimp only
  linarith

theorem extravasationFlux_monotone_permeability {p₁ p₂ area cP cT : ℝ}
    (hp : p₁ ≤ p₂) (ha : 0 ≤ area) (hc : cT ≤ cP) :
    p₁ * area * (cP - cT) ≤ p₂ * area * (cP - cT) := by
  have h1 : 0 ≤ area * (cP - cT) := mul_nonneg ha (sub_nonneg.mpr hc)
  nlinarith

theorem zero_permeability_blocks_extravasation (area pv pi cP cT : ℝ) (ha : 0 ≤ area) :
    extravasationFlux ⟨0, area, pv, pi, le_rfl, ha⟩ cP cT = 0 := by
  unfold extravasationFlux
  simp

end Stratum.Universal.BtbExtravasationInvariants
