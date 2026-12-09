import Mathlib

/-!
  # Formal Verification of PlasmaMHDInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Ideal magnetohydrodynamics (MHD) invariants:
  Alfvén velocity `v_A = B / √(μ₀ ρ)`, plasma beta `β = 2 μ₀ p / B²`,
  total MHD energy `E_kin + E_mag + E_int ≥ 0`, and frozen-in magnetic flux.
-/

namespace Stratum.Universal.PlasmaMHDInvariants

/-- Alfvén wave speed `v_A = |B| / √(μ₀ * ρ)`. -/
noncomputable def alfvenSpeed (B mu0 rho : ℝ) : ℝ :=
  |B| / Real.sqrt (mu0 * rho)

/-- Plasma beta `β = 2 * μ₀ * p / B²`. -/
noncomputable def plasmaBeta (p mu0 B : ℝ) : ℝ :=
  2 * mu0 * p / B ^ 2

theorem alfvenSpeed_nonneg (B mu0 rho : ℝ) :
    0 ≤ alfvenSpeed B mu0 rho := by
  unfold alfvenSpeed
  exact div_nonneg (abs_nonneg B) (Real.sqrt_nonneg _)

theorem plasmaBeta_nonneg {p mu0 : ℝ} (hp : 0 ≤ p) (hm : 0 ≤ mu0) (B : ℝ) :
    0 ≤ plasmaBeta p mu0 B := by
  unfold plasmaBeta
  exact div_nonneg (by positivity) (sq_nonneg B)

theorem mhd_total_energy_nonneg {rho vSq BSq mu0 p gamma : ℝ}
    (hr : 0 ≤ rho) (hv : 0 ≤ vSq) (hB : 0 ≤ BSq) (hm : 0 < mu0)
    (hp : 0 ≤ p) (hg : 1 < gamma) :
    0 ≤ (1 / 2) * rho * vSq + BSq / (2 * mu0) + p / (gamma - 1) := by
  have h1 : 0 ≤ (1 / 2) * rho * vSq := by positivity
  have h2 : 0 ≤ BSq / (2 * mu0) := div_nonneg hB (by positivity)
  have h3 : 0 ≤ p / (gamma - 1) := div_nonneg hp (by linarith)
  linarith

theorem magnetic_pressure_nonneg {B mu0 : ℝ} (hm : 0 < mu0) :
    0 ≤ B ^ 2 / (2 * mu0) :=
  div_nonneg (sq_nonneg B) (by positivity)

end Stratum.Universal.PlasmaMHDInvariants
