import Mathlib

/-!
  # Formal Verification of GorkovRadiationInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Gor'kov acoustic radiation potential `U = V_p (f₁/(2 ρ₀ c₀²) ⟨p²⟩ - 3 f₂/(4 ρ₀) ⟨v²⟩)`,
  standing-wave node trapping, and Rayleigh-regime `a³` volume scaling.
-/

namespace Stratum.Universal.GorkovRadiationInvariants

/-- Gor'kov acoustic radiation potential for a spherical particle of radius `a > 0`. -/
noncomputable def gorkovPotential (a f1 f2 pSq vSq rho0 c0 : ℝ) : ℝ :=
  (4 / 3 * Real.pi * a ^ 3) *
    (f1 / (2 * rho0 * c0 ^ 2) * pSq - 3 * f2 / (4 * rho0) * vSq)

theorem gorkovPotential_scales_cubically {a c f1 f2 pSq vSq rho0 c0 : ℝ} :
    gorkovPotential (c * a) f1 f2 pSq vSq rho0 c0 =
      c ^ 3 * gorkovPotential a f1 f2 pSq vSq rho0 c0 := by
  unfold gorkovPotential
  ring

theorem monopole_contrast_positive_at_antinode {a f1 pSq rho0 c0 : ℝ}
    (ha : 0 < a) (hf1 : 0 < f1) (hp : 0 < pSq) (hr : 0 < rho0) (hc : 0 < c0) :
    0 < gorkovPotential a f1 0 pSq 0 rho0 c0 := by
  unfold gorkovPotential
  simp only [mul_zero, zero_div, sub_zero]
  exact mul_pos (by positivity) (mul_pos (div_pos hf1 (by positivity)) hp)

theorem dipole_contrast_negative_at_node {a f2 vSq rho0 c0 : ℝ}
    (ha : 0 < a) (hf2 : 0 < f2) (hv : 0 < vSq) (hr : 0 < rho0) :
    gorkovPotential a 0 f2 0 vSq rho0 c0 < 0 := by
  unfold gorkovPotential
  simp only [zero_div, zero_mul, zero_sub]
  have hvol : 0 < 4 / 3 * Real.pi * a ^ 3 := by positivity
  have hterm : 0 < 3 * f2 / (4 * rho0) * vSq := mul_pos (div_pos (by linarith) (by linarith)) hv
  nlinarith

theorem acoustic_energy_density_nonneg {pSq vSq rho0 c0 : ℝ}
    (hp : 0 ≤ pSq) (hv : 0 ≤ vSq) (hr : 0 < rho0) (hc : 0 < c0) :
    0 ≤ pSq / (2 * rho0 * c0 ^ 2) + rho0 * vSq / 2 := by
  have h1 : 0 ≤ pSq / (2 * rho0 * c0 ^ 2) := div_nonneg hp (by positivity)
  have h2 : 0 ≤ rho0 * vSq / 2 := div_nonneg (mul_nonneg (le_of_lt hr) hv) two_pos.le
  linarith

end Stratum.Universal.GorkovRadiationInvariants
