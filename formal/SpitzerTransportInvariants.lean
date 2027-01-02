import Mathlib

/-!
  # Formal Verification of SpitzerTransportInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Spitzer-Härm plasma thermal & electrical transport:
  parallel electron thermal conductivity `κ_∥ ∝ T^{5/2} / (Z ln Λ)`,
  Spitzer electrical resistivity `η_∥ ∝ Z ln Λ / T^{3/2}`,
  and Wiedemann-Franz Lorentz ratio scaling.
-/

namespace Stratum.Universal.SpitzerTransportInvariants

/-- Spitzer-Härm parallel electron thermal conductivity `κ_∥ = c_κ * T^{5/2} / (Z * lnΛ)`. -/
noncomputable def spitzerConductivity (cKappa T Z lnLambda : ℝ) : ℝ :=
  cKappa * T ^ (5 / 2 : ℝ) / (Z * lnLambda)

/-- Spitzer parallel electrical resistivity `η_∥ = c_η * Z * lnΛ / T^{3/2}`. -/
noncomputable def spitzerResistivity (cEta Z lnLambda T : ℝ) : ℝ :=
  cEta * Z * lnLambda / T ^ (3 / 2 : ℝ)

theorem spitzerConductivity_pos {cKappa T Z lnLambda : ℝ}
    (hc : 0 < cKappa) (hT : 0 < T) (hZ : 0 < Z) (hl : 0 < lnLambda) :
    0 < spitzerConductivity cKappa T Z lnLambda := by
  unfold spitzerConductivity
  exact div_pos (mul_pos hc (Real.rpow_pos_of_pos hT _)) (mul_pos hZ hl)

theorem spitzerResistivity_pos {cEta Z lnLambda T : ℝ}
    (hc : 0 < cEta) (hZ : 0 < Z) (hl : 0 < lnLambda) (hT : 0 < T) :
    0 < spitzerResistivity cEta Z lnLambda T := by
  unfold spitzerResistivity
  exact div_pos (mul_pos (mul_pos hc hZ) hl) (Real.rpow_pos_of_pos hT _)

theorem hotter_plasma_higher_conductivity {cKappa T₁ T₂ Z lnLambda : ℝ}
    (hc : 0 ≤ cKappa) (hT1 : 0 ≤ T₁) (hle : T₁ ≤ T₂) (hZ : 0 < Z) (hl : 0 < lnLambda) :
    spitzerConductivity cKappa T₁ Z lnLambda ≤ spitzerConductivity cKappa T₂ Z lnLambda := by
  unfold spitzerConductivity
  apply div_le_div_of_nonneg_right _ (mul_pos hZ hl).le
  exact mul_le_mul_of_nonneg_left (Real.rpow_le_rpow hT1 hle (by norm_num)) hc

theorem higher_zeff_increases_resistivity {cEta Z₁ Z₂ lnLambda T : ℝ}
    (hc : 0 ≤ cEta) (hl : 0 ≤ lnLambda) (hT : 0 < T) (hZ : Z₁ ≤ Z₂) :
    spitzerResistivity cEta Z₁ lnLambda T ≤ spitzerResistivity cEta Z₂ lnLambda T := by
  unfold spitzerResistivity
  apply div_le_div_of_nonneg_right _ (Real.rpow_pos_of_pos hT _).le
  have h1 : cEta * Z₁ ≤ cEta * Z₂ := mul_le_mul_of_nonneg_left hZ hc
  exact mul_le_mul_of_nonneg_right h1 hl

end Stratum.Universal.SpitzerTransportInvariants
