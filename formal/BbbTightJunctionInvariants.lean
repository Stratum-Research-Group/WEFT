import Mathlib

/-!
  # Formal Verification of BbbTightJunctionInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Blood-brain barrier tight-junction paracellular permeability, Starling-Kedem-Katchalsky
  transendothelial flux, and transendothelial electrical resistance (TEER).
-/

namespace Stratum.Universal.BbbTightJunctionInvariants

/-- Endothelial tight-junction barrier parameters. -/
structure BarrierParams where
  hydraulicConductivity : ℝ
  reflectionCoeff : ℝ
  paracellularDiffusivity : ℝ
  junctionThickness : ℝ
  lp_nonneg : 0 ≤ hydraulicConductivity
  sigma_nonneg : 0 ≤ reflectionCoeff
  sigma_le_one : reflectionCoeff ≤ 1
  diff_nonneg : 0 ≤ paracellularDiffusivity
  thick_pos : 0 < junctionThickness

/-- Paracellular permeability `P_para = D * porosity / d`. -/
noncomputable def paracellularPermeability (b : BarrierParams) (porosity : ℝ) : ℝ :=
  b.paracellularDiffusivity * porosity / b.junctionThickness

/-- Starling-Kedem-Katchalsky volume flux `J_v = L_p * (ΔP - σ * Δπ)`. -/
def starlingFlux (b : BarrierParams) (deltaP deltaPi : ℝ) : ℝ :=
  b.hydraulicConductivity * (deltaP - b.reflectionCoeff * deltaPi)

theorem paracellularPermeability_nonneg (b : BarrierParams) {porosity : ℝ} (hp : 0 ≤ porosity) :
    0 ≤ paracellularPermeability b porosity := by
  unfold paracellularPermeability
  exact div_nonneg (mul_nonneg b.diff_nonneg hp) (le_of_lt b.thick_pos)

theorem paracellularPermeability_monotone_porosity (b : BarrierParams) {p₁ p₂ : ℝ}
    (hp : p₁ ≤ p₂) :
    paracellularPermeability b p₁ ≤ paracellularPermeability b p₂ := by
  unfold paracellularPermeability
  apply div_le_div_of_nonneg_right _ (le_of_lt b.thick_pos)
  exact mul_le_mul_of_nonneg_left hp b.diff_nonneg

theorem starlingFlux_osmotic_opposes (b : BarrierParams) (deltaP : ℝ) {dπ₁ dπ₂ : ℝ}
    (hπ : dπ₁ ≤ dπ₂) :
    starlingFlux b deltaP dπ₂ ≤ starlingFlux b deltaP dπ₁ := by
  unfold starlingFlux
  apply mul_le_mul_of_nonneg_left _ b.lp_nonneg
  have h : b.reflectionCoeff * dπ₁ ≤ b.reflectionCoeff * dπ₂ :=
    mul_le_mul_of_nonneg_left hπ b.sigma_nonneg
  linarith

theorem effective_oncotic_pressure_bounded (b : BarrierParams) {deltaPi : ℝ} (hπ : 0 ≤ deltaPi) :
    b.reflectionCoeff * deltaPi ≤ deltaPi := by
  nlinarith [b.sigma_le_one]

end Stratum.Universal.BbbTightJunctionInvariants
