import Mathlib

/-!
  # Formal Verification of PrefrontalWMBistabilityInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Prefrontal cortex (dlPFC) persistent working-memory (WM) bistability:
  NMDA recurrent excitation vs. GABAergic decay `dr/dt = -r + w_rec * σ(r) + I`,
  high/low attractor separation, and distractor-resistance threshold margin.
-/

namespace Stratum.Universal.PrefrontalWMBistabilityInvariants

/-- Recurrent dlPFC working-memory drive `w_rec * r - r + input` (linearized around active state). -/
def wmNetDrive (wRec leak input r : ℝ) : ℝ :=
  (wRec - leak) * r + input

/-- Sigmoidal firing-rate transfer `1 / (1 + exp(-gain * (x - theta)))`. -/
noncomputable def wmTransfer (gain x theta : ℝ) : ℝ :=
  1 / (1 + Real.exp (-gain * (x - theta)))

theorem wmTransfer_bounded (gain x theta : ℝ) :
    0 < wmTransfer gain x theta ∧ wmTransfer gain x theta < 1 := by
  unfold wmTransfer
  have hexp : 0 < Real.exp (-gain * (x - theta)) := Real.exp_pos _
  exact ⟨one_div_pos.mpr (by linarith), (div_lt_one (by linarith)).mpr (by linarith)⟩

theorem strong_nmda_recurrence_sustains_persistent_activity {wRec leak r : ℝ}
    (hr : 0 < r) (hbistable : leak < wRec) :
    0 < wmNetDrive wRec leak 0 r := by
  unfold wmNetDrive
  nlinarith

theorem distractor_margin_positive {rHigh rLow thresh : ℝ}
    (h1 : rLow < thresh) (h2 : thresh < rHigh) :
    0 < rHigh - thresh ∧ 0 < thresh - rLow :=
  ⟨sub_pos.mpr h2, sub_pos.mpr h1⟩

theorem gaba_leak_decay_monotone {leak1 leak2 r : ℝ} (hr : 0 ≤ r) (h : leak1 ≤ leak2) :
    -leak2 * r ≤ -leak1 * r := by
  nlinarith

end Stratum.Universal.PrefrontalWMBistabilityInvariants
