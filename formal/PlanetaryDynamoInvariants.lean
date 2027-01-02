import Mathlib

/-!
  # Formal Verification of PlanetaryDynamoInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Magnetohydrodynamic (MHD) planetary core dynamo:
  magnetic Reynolds number `Rm = U L / η`, Cowling anti-dynamo critical
  threshold `Rm > Rm_crit`, Elsasser number `Λ = B² / (ρ μ₀ η Ω)`,
  and ohmic dissipation non-negativity.
-/

namespace Stratum.Universal.PlanetaryDynamoInvariants

/-- Magnetic Reynolds number `Rm = U * L / η`. -/
noncomputable def magneticReynolds (U L eta : ℝ) : ℝ :=
  U * L / eta

/-- Elsasser number `Λ = B² / (ρ * μ₀ * η * Ω)`. -/
noncomputable def elsasserNumber (B rho mu0 eta omega : ℝ) : ℝ :=
  B ^ 2 / (rho * mu0 * eta * omega)

theorem magneticReynolds_pos {U L eta : ℝ} (hU : 0 < U) (hL : 0 < L) (he : 0 < eta) :
    0 < magneticReynolds U L eta := by
  unfold magneticReynolds
  exact div_pos (mul_pos hU hL) he

theorem elsasserNumber_nonneg {B rho mu0 eta omega : ℝ}
    (hr : 0 < rho) (hm : 0 < mu0) (he : 0 < eta) (ho : 0 < omega) :
    0 ≤ elsasserNumber B rho mu0 eta omega := by
  unfold elsasserNumber
  exact div_nonneg (sq_nonneg B) (by positivity)

theorem high_diffusivity_quenches_dynamo {U L eta₁ eta₂ : ℝ}
    (hU : 0 ≤ U) (hL : 0 ≤ L) (he1 : 0 < eta₁) (hle : eta₁ ≤ eta₂) :
    magneticReynolds U L eta₂ ≤ magneticReynolds U L eta₁ := by
  unfold magneticReynolds
  exact div_le_div_of_nonneg_left (mul_nonneg hU hL) he1 hle

theorem ohmic_dissipation_nonneg {eta jSq : ℝ} (he : 0 ≤ eta) (hj : 0 ≤ jSq) :
    0 ≤ eta * jSq :=
  mul_nonneg he hj

end Stratum.Universal.PlanetaryDynamoInvariants
