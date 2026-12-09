import Mathlib

/-!
  # Formal Verification of GyrokineticTurbulenceInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Tokamak gyrokinetic plasma turbulence: gyro-Bohm heat diffusivity
  `χ_gB = ρ_s² * c_s / L`, Larmor radius `ρ_s = c_s / Ω_i`,
  and zonal-flow E×B shearing suppression `γ_eff = max 0 (γ_lin - γ_E)`.
-/

namespace Stratum.Universal.GyrokineticTurbulenceInvariants

/-- Gyro-Bohm diffusivity `χ_gB = ρ_s² * c_s / L`. -/
noncomputable def gyroBohmDiffusivity (rhoS cS L : ℝ) : ℝ :=
  rhoS ^ 2 * cS / L

/-- Effective linear growth rate after `E × B` zonal-flow shearing `max 0 (γ_lin - γ_E)`. -/
def effectiveGrowthRate (gammaLin gammaE : ℝ) : ℝ :=
  max 0 (gammaLin - gammaE)

theorem gyroBohmDiffusivity_pos {rhoS cS L : ℝ} (hr : rhoS ≠ 0) (hc : 0 < cS) (hL : 0 < L) :
    0 < gyroBohmDiffusivity rhoS cS L := by
  unfold gyroBohmDiffusivity
  exact div_pos (mul_pos (sq_pos_of_ne_zero hr) hc) hL

theorem effectiveGrowthRate_nonneg (gammaLin gammaE : ℝ) :
    0 ≤ effectiveGrowthRate gammaLin gammaE :=
  le_max_left 0 _

theorem zonal_flow_quenches_turbulence {gammaLin gammaE : ℝ} (h : gammaLin ≤ gammaE) :
    effectiveGrowthRate gammaLin gammaE = 0 := by
  unfold effectiveGrowthRate
  exact max_eq_left (sub_nonpos.mpr h)

theorem zonal_flow_shearing_monotone (gammaLin : ℝ) {gE₁ gE₂ : ℝ} (h : gE₁ ≤ gE₂) :
    effectiveGrowthRate gammaLin gE₂ ≤ effectiveGrowthRate gammaLin gE₁ := by
  unfold effectiveGrowthRate
  exact max_le_max_left 0 (by linarith)

end Stratum.Universal.GyrokineticTurbulenceInvariants
