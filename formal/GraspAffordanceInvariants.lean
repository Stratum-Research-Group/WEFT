import Mathlib

/-!
  # Formal Verification of GraspAffordanceInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Robotic / visuomotor grasp affordance: Coulomb friction cone stability
  `|f_t| ≤ μ f_n`, antipodal force-closure margin, and grip aperture bounds.
-/

namespace Stratum.Universal.GraspAffordanceInvariants

/-- Coulomb friction cone constraint `|f_tangent| ≤ μ * f_normal` with `μ ≥ 0, f_normal ≥ 0`. -/
structure GraspContact where
  mu : ℝ
  normalForce : ℝ
  tangentForce : ℝ
  mu_nonneg : 0 ≤ mu
  normal_nonneg : 0 ≤ normalForce
  friction_cone : |tangentForce| ≤ mu * normalForce

theorem graspContact_total_force_bounded (c : GraspContact) :
    c.tangentForce ^ 2 ≤ (c.mu * c.normalForce) ^ 2 := by
  have h1 : |c.tangentForce| ≤ |c.mu * c.normalForce| := by
    rw [abs_of_nonneg (mul_nonneg c.mu_nonneg c.normal_nonneg)]
    exact c.friction_cone
  exact sq_le_sq.mpr h1

theorem graspContact_zero_normal_implies_zero_tangent (mu tangent : ℝ) (hmu : 0 ≤ mu)
    (hcone : |tangent| ≤ mu * 0) :
    tangent = 0 := by
  rw [mul_zero] at hcone
  exact abs_nonpos_iff.mp hcone

theorem antipodal_squeeze_margin_nonneg {f1 f2 : ℝ} (h1 : 0 ≤ f1) (h2 : 0 ≤ f2) :
    0 ≤ min f1 f2 :=
  le_min h1 h2

theorem grip_aperture_within_span {width maxSpan : ℝ} (hw : 0 ≤ width) (hs : width ≤ maxSpan) :
    0 ≤ maxSpan - width :=
  sub_nonneg.mpr hs

end Stratum.Universal.GraspAffordanceInvariants
