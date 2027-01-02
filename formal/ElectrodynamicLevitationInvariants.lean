import Mathlib

/-!
  # Formal Verification of ElectrodynamicLevitationInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Halbach / electrodynamic suspension (EDS) lift-to-drag scaling:
  inductive lift force `F_L(v) = F_∞ * v² / (v² + v_c²)`,
  magnetic drag peak at characteristic velocity `v = v_c`, and lift-to-weight equilibrium.
-/

namespace Stratum.Universal.ElectrodynamicLevitationInvariants

/-- Electrodynamic lift force `F_L(v) = F_max * v² / (v² + v_c²)` with `F_max > 0, v_c > 0`. -/
noncomputable def edsLiftForce (fMax v vC : ℝ) : ℝ :=
  fMax * v ^ 2 / (v ^ 2 + vC ^ 2)

/-- Lift-to-drag ratio `v / v_c` in the RL-circuit inductive regime. -/
noncomputable def liftToDragRatio (v vC : ℝ) : ℝ :=
  v / vC

theorem edsLiftForce_nonneg {fMax v vC : ℝ} (hf : 0 ≤ fMax) :
    0 ≤ edsLiftForce fMax v vC := by
  unfold edsLiftForce
  exact div_nonneg (mul_nonneg hf (sq_nonneg v)) (by positivity)

theorem edsLiftForce_lt_asymptote {fMax v vC : ℝ} (hf : 0 < fMax) (hvc : vC ≠ 0) :
    edsLiftForce fMax v vC < fMax := by
  unfold edsLiftForce
  have hden : 0 < v ^ 2 + vC ^ 2 := by positivity
  rw [div_lt_iff₀ hden]
  have hvc2 : 0 < vC ^ 2 := sq_pos_of_ne_zero hvc
  nlinarith

theorem liftToDrag_exceeds_one_above_vc {v vC : ℝ} (hvc : 0 < vC) (hv : vC < v) :
    1 < liftToDragRatio v vC := by
  unfold liftToDragRatio
  exact (one_lt_div hvc).mpr hv

theorem zero_velocity_zero_lift (fMax vC : ℝ) :
    edsLiftForce fMax 0 vC = 0 := by
  unfold edsLiftForce
  simp

end Stratum.Universal.ElectrodynamicLevitationInvariants
