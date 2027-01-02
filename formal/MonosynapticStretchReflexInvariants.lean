import Mathlib

/-!
  # Formal Verification of MonosynapticStretchReflexInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Ia-afferent monosynaptic stretch reflex (myotatic arc):
  muscle spindle stretch sensitivity `r_Ia = k * max 0 (ΔL)`,
  synaptic delay bound, and proportional restoring torque.
-/

namespace Stratum.Universal.MonosynapticStretchReflexInvariants

/-- Ia muscle spindle afferent firing rate `k_spindle * max 0 (stretch - restLen)`. -/
def spindleRate (kSpindle stretch restLen : ℝ) : ℝ :=
  kSpindle * max 0 (stretch - restLen)

/-- Alpha motoneuron reflex torque `T = g_reflex * r_Ia`. -/
def reflexRestoringTorque (gReflex rIa : ℝ) : ℝ :=
  gReflex * rIa

theorem spindleRate_nonneg {kSpindle : ℝ} (hk : 0 ≤ kSpindle) (stretch restLen : ℝ) :
    0 ≤ spindleRate kSpindle stretch restLen := by
  unfold spindleRate
  exact mul_nonneg hk (le_max_left 0 _)

theorem shortened_muscle_silent_spindle (kSpindle stretch restLen : ℝ) (h : stretch ≤ restLen) :
    spindleRate kSpindle stretch restLen = 0 := by
  unfold spindleRate
  rw [max_eq_left (sub_nonpos.mpr h), mul_zero]

theorem reflex_torque_monotone_stretch {kSpindle gReflex restLen s₁ s₂ : ℝ}
    (hk : 0 ≤ kSpindle) (hg : 0 ≤ gReflex) (hs : s₁ ≤ s₂) :
    reflexRestoringTorque gReflex (spindleRate kSpindle s₁ restLen) ≤
      reflexRestoringTorque gReflex (spindleRate kSpindle s₂ restLen) := by
  unfold reflexRestoringTorque spindleRate
  exact mul_le_mul_of_nonneg_left
    (mul_le_mul_of_nonneg_left (max_le_max_left 0 (by linarith)) hk) hg

theorem monosynaptic_delay_pos {axonalLen conductionVel synDelay : ℝ}
    (hL : 0 < axonalLen) (hv : 0 < conductionVel) (hs : 0 < synDelay) :
    0 < axonalLen / conductionVel + synDelay := by
  linarith [div_pos hL hv]

end Stratum.Universal.MonosynapticStretchReflexInvariants
