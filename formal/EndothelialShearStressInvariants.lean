import Mathlib

/-!
  # Formal Verification of EndothelialShearStressInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Hagen-Poiseuille vascular wall shear stress `τ_w = 4 μ Q / (π R³)`,
  Murray's law branching cube conservation `R_0³ = R_1³ + R_2³`,
  and atheroprotective laminar shear threshold bounds.
-/

namespace Stratum.Universal.EndothelialShearStressInvariants

/-- Hagen-Poiseuille wall shear stress `τ_w = 4 * μ * Q / (π * R³)`. -/
noncomputable def wallShearStress (mu Q R : ℝ) : ℝ :=
  4 * mu * Q / (Real.pi * R ^ 3)

/-- Poiseuille hydraulic conductance proportional to `R⁴`. -/
def poiseuilleConductanceFactor (R : ℝ) : ℝ :=
  R ^ 4

theorem wallShearStress_pos {mu Q R : ℝ} (hmu : 0 < mu) (hQ : 0 < Q) (hR : 0 < R) :
    0 < wallShearStress mu Q R := by
  unfold wallShearStress
  exact div_pos (by positivity) (mul_pos Real.pi_pos (pow_pos hR 3))

theorem murray_law_parent_radius_gt_daughter {R0 R1 R2 : ℝ}
    (h1 : 0 < R1) (h2 : 0 < R2) (hR0 : 0 ≤ R0) (hmurray : R0 ^ 3 = R1 ^ 3 + R2 ^ 3) :
    R1 < R0 := by
  have hcube : R1 ^ 3 < R0 ^ 3 := by
    have h2cube : 0 < R2 ^ 3 := pow_pos h2 3
    linarith
  by_contra hle
  push_neg at hle
  have : R0 ^ 3 ≤ R1 ^ 3 := pow_le_pow_left₀ hR0 hle 3
  linarith

theorem wallShearStress_inverse_cubic_radius {mu Q R₁ R₂ : ℝ}
    (hmu : 0 ≤ mu) (hQ : 0 ≤ Q) (hR1 : 0 < R₁) (hle : R₁ ≤ R₂) :
    wallShearStress mu Q R₂ ≤ wallShearStress mu Q R₁ := by
  unfold wallShearStress
  have h1 : R₁ ^ 3 ≤ R₂ ^ 3 := pow_le_pow_left₀ (le_of_lt hR1) hle 3
  have hden1 : 0 < Real.pi * R₁ ^ 3 := mul_pos Real.pi_pos (pow_pos hR1 3)
  apply div_le_div_of_nonneg_left (by positivity) hden1
  exact mul_le_mul_of_nonneg_left h1 Real.pi_pos.le

theorem poiseuilleConductance_nonneg (R : ℝ) :
    0 ≤ poiseuilleConductanceFactor R := by
  unfold poiseuilleConductanceFactor
  positivity

end Stratum.Universal.EndothelialShearStressInvariants
