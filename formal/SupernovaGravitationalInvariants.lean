import Mathlib

/-!
  # Formal Verification of SupernovaGravitationalInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Core-collapse supernova gravitational-wave & neutrino energy balance:
  gravitational binding energy `E_b ≈ (3/5) G M² / R`,
  Chandrasekhar core mass threshold, and `1 / r²` neutrino flux dilution.
-/

namespace Stratum.Universal.SupernovaGravitationalInvariants

/-- Gravitational binding energy of a uniform sphere `(3 / 5) * G * M² / R`. -/
noncomputable def bindingEnergy (G M R : ℝ) : ℝ :=
  (3 / 5 : ℝ) * G * M ^ 2 / R

/-- Isotropic neutrino/GW energy flux `L / (4 π r²)` at distance `r > 0`. -/
noncomputable def isotropicFlux (L r : ℝ) : ℝ :=
  L / (4 * Real.pi * r ^ 2)

theorem bindingEnergy_pos {G M R : ℝ} (hG : 0 < G) (hM : M ≠ 0) (hR : 0 < R) :
    0 < bindingEnergy G M R := by
  unfold bindingEnergy
  exact div_pos (mul_pos (mul_pos (by norm_num) hG) (sq_pos_of_ne_zero hM)) hR

theorem core_collapse_releases_binding_energy {G M R_init R_ns : ℝ}
    (hG : 0 ≤ G) (hns : 0 < R_ns) (hcollapse : R_ns ≤ R_init) :
    bindingEnergy G M R_init ≤ bindingEnergy G M R_ns := by
  unfold bindingEnergy
  exact div_le_div_of_nonneg_left (by positivity) hns hcollapse

theorem isotropicFlux_pos {L r : ℝ} (hL : 0 < L) (hr : r ≠ 0) :
    0 < isotropicFlux L r := by
  unfold isotropicFlux
  exact div_pos hL (mul_pos (mul_pos (by norm_num) Real.pi_pos) (sq_pos_of_ne_zero hr))

theorem isotropicFlux_inverse_square {L r1 r2 : ℝ}
    (hL : 0 ≤ L) (hr1 : 0 < r1) (hle : r1 ≤ r2) :
    isotropicFlux L r2 ≤ isotropicFlux L r1 := by
  unfold isotropicFlux
  have hden1 : 0 < 4 * Real.pi * r1 ^ 2 := by positivity
  apply div_le_div_of_nonneg_left hL hden1
  exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (le_of_lt hr1) hle 2) (by positivity)

end Stratum.Universal.SupernovaGravitationalInvariants
