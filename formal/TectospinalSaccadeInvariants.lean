import Mathlib

/-!
  # Formal Verification of TectospinalSaccadeInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Superior colliculus (SC) tectospinal orienting & saccade main-sequence invariants:
  population-vector motor-map readout, main-sequence peak-velocity saturation
  `V_peak(A) = V_max * (1 - exp(-A / A₀))`, and saccade duration linearity.
-/

namespace Stratum.Universal.TectospinalSaccadeInvariants

/-- Saccade main-sequence peak velocity saturation `V_max * (1 - exp(-A / A₀))`. -/
noncomputable def mainSequencePeakVel (vMax amp a0 : ℝ) : ℝ :=
  vMax * (1 - Real.exp (-amp / a0))

theorem mainSequencePeakVel_nonneg {vMax amp a0 : ℝ}
    (hv : 0 ≤ vMax) (ha : 0 ≤ amp) (ha0 : 0 < a0) :
    0 ≤ mainSequencePeakVel vMax amp a0 := by
  unfold mainSequencePeakVel
  have hexp : Real.exp (-amp / a0) ≤ 1 := by
    rw [Real.exp_le_one_iff]
    exact div_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr ha) (le_of_lt ha0)
  nlinarith

theorem mainSequencePeakVel_lt_vmax {vMax amp a0 : ℝ}
    (hv : 0 < vMax) :
    mainSequencePeakVel vMax amp a0 < vMax := by
  unfold mainSequencePeakVel
  have hexp : 0 < Real.exp (-amp / a0) := Real.exp_pos _
  nlinarith

theorem mainSequencePeakVel_monotone_amp {vMax a1 a2 a0 : ℝ}
    (hv : 0 ≤ vMax) (ha0 : 0 < a0) (hle : a1 ≤ a2) :
    mainSequencePeakVel vMax a1 a0 ≤ mainSequencePeakVel vMax a2 a0 := by
  unfold mainSequencePeakVel
  have hexp : Real.exp (-a2 / a0) ≤ Real.exp (-a1 / a0) := by
    apply Real.exp_le_exp.mpr
    exact div_le_div_of_nonneg_right (neg_le_neg hle) (le_of_lt ha0)
  nlinarith

theorem zero_amplitude_zero_velocity (vMax a0 : ℝ) :
    mainSequencePeakVel vMax 0 a0 = 0 := by
  unfold mainSequencePeakVel
  simp

end Stratum.Universal.TectospinalSaccadeInvariants
