import Mathlib

/-!
  # Formal Verification of GlymphaticAqp4Invariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Glymphatic perivascular clearance & astrocytic AQP4 water-channel polarization:
  sleep-state interstitial expansion `α_sleep > α_wake`, convective Peclet number
  `Pe = v * L / D`, and amyloid-β clearance rate monotonicity.
-/

namespace Stratum.Universal.GlymphaticAqp4Invariants

/-- Glymphatic convective-diffusive transport parameters. -/
structure GlymphaticTransport where
  aqp4Polarization : ℝ
  interstitialPorosity : ℝ
  flowVelocity : ℝ
  diffusivity : ℝ
  pol_nonneg : 0 ≤ aqp4Polarization
  por_pos : 0 < interstitialPorosity
  vel_nonneg : 0 ≤ flowVelocity
  diff_pos : 0 < diffusivity

/-- Glymphatic Péclet number `Pe = v * L / D` over characteristic perivascular length `L`. -/
noncomputable def pecletNumber (g : GlymphaticTransport) (L : ℝ) : ℝ :=
  g.flowVelocity * L / g.diffusivity

/-- AQP4-mediated convective solute clearance rate `k_clear = pol * por * v`. -/
def glymphaticClearanceRate (g : GlymphaticTransport) : ℝ :=
  g.aqp4Polarization * g.interstitialPorosity * g.flowVelocity

theorem pecletNumber_nonneg (g : GlymphaticTransport) {L : ℝ} (hL : 0 ≤ L) :
    0 ≤ pecletNumber g L := by
  unfold pecletNumber
  exact div_nonneg (mul_nonneg g.vel_nonneg hL) (le_of_lt g.diff_pos)

theorem glymphaticClearanceRate_nonneg (g : GlymphaticTransport) :
    0 ≤ glymphaticClearanceRate g := by
  unfold glymphaticClearanceRate
  exact mul_nonneg (mul_nonneg g.pol_nonneg (le_of_lt g.por_pos)) g.vel_nonneg

theorem sleep_porosity_expansion_boosts_clearance {pol v porWake porSleep : ℝ}
    (hpol : 0 ≤ pol) (hv : 0 ≤ v) (hpw : 0 < porWake) (hps : 0 < porSleep)
    (hsleep : porWake ≤ porSleep) :
    glymphaticClearanceRate ⟨pol, porWake, v, 1, hpol, hpw, hv, one_pos⟩ ≤
      glymphaticClearanceRate ⟨pol, porSleep, v, 1, hpol, hps, hv, one_pos⟩ := by
  unfold glymphaticClearanceRate
  dsimp only
  have h1 : pol * porWake ≤ pol * porSleep := mul_le_mul_of_nonneg_left hsleep hpol
  exact mul_le_mul_of_nonneg_right h1 hv

theorem amyloid_exponential_clearance_decay {c0 k t₁ t₂ : ℝ}
    (hc : 0 ≤ c0) (hk : 0 ≤ k) (ht : t₁ ≤ t₂) :
    c0 * Real.exp (-k * t₂) ≤ c0 * Real.exp (-k * t₁) := by
  apply mul_le_mul_of_nonneg_left _ hc
  apply Real.exp_le_exp.mpr
  nlinarith

end Stratum.Universal.GlymphaticAqp4Invariants
