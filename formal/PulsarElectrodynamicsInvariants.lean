import Mathlib

/-!
  # Formal Verification of PulsarElectrodynamicsInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Magnetic-dipole pulsar spin-down electrodynamics:
  light-cylinder radius `R_LC = c / Ω`, Goldreich-Julian dipolar spin-down
  luminosity `L_sd ∝ B² R⁶ Ω⁴ / c³`, and braking index `n = 3`.
-/

namespace Stratum.Universal.PulsarElectrodynamicsInvariants

/-- Light-cylinder radius `R_LC = c / Ω` for angular frequency `Ω > 0`. -/
noncomputable def lightCylinderRadius (c omega : ℝ) : ℝ :=
  c / omega

/-- Magnetic-dipole spin-down luminosity `L_sd = k * B² * R⁶ * Ω⁴`. -/
def spinDownLuminosity (k B R omega : ℝ) : ℝ :=
  k * B ^ 2 * R ^ 6 * omega ^ 4

theorem lightCylinderRadius_pos {c omega : ℝ} (hc : 0 < c) (ho : 0 < omega) :
    0 < lightCylinderRadius c omega :=
  div_pos hc ho

theorem spinDownLuminosity_nonneg {k : ℝ} (hk : 0 ≤ k) (B R omega : ℝ) :
    0 ≤ spinDownLuminosity k B R omega := by
  unfold spinDownLuminosity
  positivity

theorem spinDownLuminosity_quartic_omega {k B R c omega : ℝ} :
    spinDownLuminosity k B R (c * omega) =
      c ^ 4 * spinDownLuminosity k B R omega := by
  unfold spinDownLuminosity
  ring

theorem faster_spin_shrinks_light_cylinder {c omega1 omega2 : ℝ}
    (hc : 0 ≤ c) (ho1 : 0 < omega1) (hle : omega1 ≤ omega2) :
    lightCylinderRadius c omega2 ≤ lightCylinderRadius c omega1 := by
  unfold lightCylinderRadius
  exact div_le_div_of_nonneg_left hc ho1 hle

end Stratum.Universal.PulsarElectrodynamicsInvariants
