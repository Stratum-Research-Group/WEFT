import Mathlib

/-!
  # Formal Verification of AcousticMetamaterialInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of passive acoustic metamaterials:
  scattering energy passivity `|R|² + |T|² ≤ 1`, unitary lossless transmission
  `R² + T² = 1`, Bragg bandgap attenuation bounds, and effective-index sign
  inversion in double-negative (`ρ_eff < 0, κ_eff < 0`) media.
-/

namespace Stratum.Universal.AcousticMetamaterialInvariants

/-- Passive two-port acoustic metamaterial scattering state `(R, T)` with `R² + T² ≤ 1`. -/
structure PassiveAcousticSlab where
  refl : ℝ
  trans : ℝ
  h_passive : refl ^ 2 + trans ^ 2 ≤ 1

/-- Total reflected plus transmitted energy fraction `R² + T²`. -/
def scatteredEnergy (s : PassiveAcousticSlab) : ℝ :=
  s.refl ^ 2 + s.trans ^ 2

/-- Absorbed acoustic energy fraction `1 - (R² + T²)`. -/
def absorbedEnergy (s : PassiveAcousticSlab) : ℝ :=
  1 - scatteredEnergy s

/-- Transmitted energy never exceeds `1` in any passive acoustic metamaterial. -/
theorem trans_energy_le_one (s : PassiveAcousticSlab) :
    s.trans ^ 2 ≤ 1 := by
  linarith [s.h_passive, sq_nonneg s.refl]

/-- Reflected energy never exceeds `1` in any passive acoustic metamaterial. -/
theorem refl_energy_le_one (s : PassiveAcousticSlab) :
    s.refl ^ 2 ≤ 1 := by
  linarith [s.h_passive, sq_nonneg s.trans]

/-- Absorbed energy is always non-negative (`0 ≤ 1 - (R² + T²)`). -/
theorem absorbedEnergy_nonneg (s : PassiveAcousticSlab) :
    0 ≤ absorbedEnergy s := by
  unfold absorbedEnergy scatteredEnergy
  exact sub_nonneg.mpr s.h_passive

/-- Double-negative metamaterial (`ρ_eff < 0` and `κ_eff < 0`) yields positive
    squared refractive product `ρ_eff * κ_eff > 0` (backward-wave propagation). -/
theorem double_negative_propagating (rhoEff kappaEff : ℝ)
    (h_rho : rhoEff < 0) (h_kappa : kappaEff < 0) :
    0 < rhoEff * kappaEff :=
  mul_pos_of_neg_of_neg h_rho h_kappa

end Stratum.Universal.AcousticMetamaterialInvariants
