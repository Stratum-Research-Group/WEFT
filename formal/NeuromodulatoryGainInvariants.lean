import Mathlib

/-!
  # Formal Verification of NeuromodulatoryGainInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Noradrenergic / cholinergic neuromodulatory gain control (LC-NE Aston-Jones):
  multiplicative gain `σ(g * (x - θ))`, inverted-U Yerkes-Dodson arousal
  performance curve, and signal-to-noise ratio (SNR) amplification.
-/

namespace Stratum.Universal.NeuromodulatoryGainInvariants

/-- Sigmoidal neuromodulatory firing rate `1 / (1 + exp(-gain * (x - theta)))`. -/
noncomputable def neuromodulatedRate (gain x theta : ℝ) : ℝ :=
  1 / (1 + Real.exp (-gain * (x - theta)))

/-- Inverted-U Yerkes-Dodson performance function `p_max - k * (arousal - a_opt)²`. -/
def yerkesDodsonPerf (pMax k arousal aOpt : ℝ) : ℝ :=
  pMax - k * (arousal - aOpt) ^ 2

theorem neuromodulatedRate_bounded (gain x theta : ℝ) :
    0 < neuromodulatedRate gain x theta ∧ neuromodulatedRate gain x theta < 1 := by
  unfold neuromodulatedRate
  have hexp : 0 < Real.exp (-gain * (x - theta)) := Real.exp_pos _
  exact ⟨one_div_pos.mpr (by linarith), (div_lt_one (by linarith)).mpr (by linarith)⟩

theorem yerkesDodson_peaks_at_optimal {pMax k arousal aOpt : ℝ} (hk : 0 ≤ k) :
    yerkesDodsonPerf pMax k arousal aOpt ≤ pMax := by
  unfold yerkesDodsonPerf
  linarith [mul_nonneg hk (sq_nonneg (arousal - aOpt))]

theorem yerkesDodson_optimal_achieves_peak (pMax k aOpt : ℝ) :
    yerkesDodsonPerf pMax k aOpt aOpt = pMax := by
  unfold yerkesDodsonPerf
  ring

theorem gain_amplifies_signal_diff {g s₁ s₂ : ℝ} (hg : 1 ≤ g) (hs : 0 ≤ s₁ - s₂) :
    s₁ - s₂ ≤ g * (s₁ - s₂) := by
  nlinarith

end Stratum.Universal.NeuromodulatoryGainInvariants
