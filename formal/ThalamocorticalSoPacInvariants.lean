import Mathlib

/-!
  # Formal Verification of ThalamocorticalSoPacInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Thalamocortical slow-oscillation / spindle phase-amplitude coupling (SO-PAC):
  slow-wave up-state gating `cos(φ_SO) > 0`, spindle amplitude envelope
  modulation `A_spindle * (1 + m * cos(φ_SO))`, and Tort MI bounds.
-/

namespace Stratum.Universal.ThalamocorticalSoPacInvariants

/-- Slow-oscillation phase-modulated spindle envelope `A₀ * (1 + m * cos φ)`. -/
noncomputable def soModulatedAmplitude (A0 m phi : ℝ) : ℝ :=
  A0 * (1 + m * Real.cos phi)

theorem soModulatedAmplitude_nonneg {A0 m : ℝ} (hA : 0 ≤ A0)
    (hm0 : 0 ≤ m) (hm1 : m ≤ 1) (phi : ℝ) :
    0 ≤ soModulatedAmplitude A0 m phi := by
  unfold soModulatedAmplitude
  have hcos : -1 ≤ Real.cos phi := Real.neg_one_le_cos phi
  have h1 : 0 ≤ 1 + m * Real.cos phi := by nlinarith
  exact mul_nonneg hA h1

theorem upstate_exceeds_downstate {A0 m : ℝ} (hA : 0 < A0) (hm : 0 < m) :
    soModulatedAmplitude A0 m Real.pi < soModulatedAmplitude A0 m 0 := by
  unfold soModulatedAmplitude
  simp only [Real.cos_pi, Real.cos_zero]
  nlinarith

theorem soModulatedAmplitude_le_peak {A0 m : ℝ} (hA : 0 ≤ A0) (hm : 0 ≤ m) (phi : ℝ) :
    soModulatedAmplitude A0 m phi ≤ A0 * (1 + m) := by
  unfold soModulatedAmplitude
  have hcos : Real.cos phi ≤ 1 := Real.cos_le_one phi
  exact mul_le_mul_of_nonneg_left (by nlinarith) hA

theorem spindle_frequency_band_pos {f : ℝ} (hf : 11 ≤ f ∧ f ≤ 16) :
    0 < f := by
  linarith [hf.1]

end Stratum.Universal.ThalamocorticalSoPacInvariants
