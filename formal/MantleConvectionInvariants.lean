import Mathlib

/-!
  # Formal Verification of MantleConvectionInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Rayleigh-Bénard planetary mantle convection:
  Rayleigh number `Ra = ρ g α ΔT D³ / (κ η)`, convective instability threshold
  `Ra > Ra_c`, and Nusselt number heat-flux scaling `Nu ∝ Ra^{1/3}`.
-/

namespace Stratum.Universal.MantleConvectionInvariants

/-- Planetary mantle Rayleigh number `Ra = rho * g * alpha * dT * D^3 / (kappa * eta)`. -/
noncomputable def rayleighNumber (rho g alpha dT D kappa eta : ℝ) : ℝ :=
  rho * g * alpha * dT * D ^ 3 / (kappa * eta)

/-- Convective Nusselt number scaling `Nu = (Ra / Ra_c) ^ (1 / 3)`. -/
noncomputable def nusseltScaling (Ra RaCrit : ℝ) : ℝ :=
  (Ra / RaCrit) ^ (1 / 3 : ℝ)

theorem rayleighNumber_pos {rho g alpha dT D kappa eta : ℝ}
    (hr : 0 < rho) (hg : 0 < g) (ha : 0 < alpha) (hdT : 0 < dT)
    (hD : 0 < D) (hk : 0 < kappa) (he : 0 < eta) :
    0 < rayleighNumber rho g alpha dT D kappa eta := by
  unfold rayleighNumber
  exact div_pos (by positivity) (mul_pos hk he)

theorem rayleighNumber_cubic_depth {rho g alpha dT c D kappa eta : ℝ} :
    rayleighNumber rho g alpha dT (c * D) kappa eta =
      c ^ 3 * rayleighNumber rho g alpha dT D kappa eta := by
  unfold rayleighNumber
  ring

theorem nusseltScaling_gt_one_above_critical {Ra RaCrit : ℝ}
    (hc : 0 < RaCrit) (hconv : RaCrit < Ra) :
    1 < nusseltScaling Ra RaCrit := by
  unfold nusseltScaling
  have hrat : 1 < Ra / RaCrit := (one_lt_div hc).mpr hconv
  exact Real.one_lt_rpow hrat (by norm_num)

theorem viscosity_opposes_rayleigh {num eta₁ eta₂ : ℝ}
    (hnum : 0 ≤ num) (he1 : 0 < eta₁) (hle : eta₁ ≤ eta₂) :
    num / eta₂ ≤ num / eta₁ :=
  div_le_div_of_nonneg_left hnum he1 hle

end Stratum.Universal.MantleConvectionInvariants
