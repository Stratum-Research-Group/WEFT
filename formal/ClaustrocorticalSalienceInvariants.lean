import Mathlib

/-!
  # Formal Verification of ClaustrocorticalSalienceInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Claustrocortical salience gating, anterior insula / ACC gain modulation,
  and attentional switching threshold invariants.
-/

namespace Stratum.Universal.ClaustrocorticalSalienceInvariants

/-- Claustrocortical salience gate with bottom-up sensory surprise and top-down ACC gain. -/
structure SalienceGate where
  sensorySurprise : ℝ
  topDownGain : ℝ
  inhibitoryThreshold : ℝ
  gain_nonneg : 0 ≤ topDownGain

/-- Net claustrocortical salience drive `S = gain * surprise - threshold`. -/
def salienceDrive (g : SalienceGate) : ℝ :=
  g.topDownGain * g.sensorySurprise - g.inhibitoryThreshold

/-- Soft-gated salience switch output `max 0 (salienceDrive g)`. -/
def gatedOutput (g : SalienceGate) : ℝ :=
  max 0 (salienceDrive g)

theorem gatedOutput_nonneg (g : SalienceGate) :
    0 ≤ gatedOutput g :=
  le_max_left 0 _

theorem salienceDrive_monotone_surprise (gain thresh s₁ s₂ : ℝ)
    (hg : 0 ≤ gain) (hs : s₁ ≤ s₂) :
    salienceDrive ⟨s₁, gain, thresh, hg⟩ ≤ salienceDrive ⟨s₂, gain, thresh, hg⟩ := by
  unfold salienceDrive
  dsimp only
  nlinarith

theorem salienceDrive_above_threshold_activates (g : SalienceGate)
    (h : g.inhibitoryThreshold < g.topDownGain * g.sensorySurprise) :
    0 < gatedOutput g := by
  unfold gatedOutput salienceDrive
  exact lt_max_of_lt_right (sub_pos.mpr h)

theorem zero_gain_suppresses_sensory_input (s thresh : ℝ) (ht : 0 ≤ thresh) :
    gatedOutput ⟨s, 0, thresh, le_rfl⟩ = 0 := by
  unfold gatedOutput salienceDrive
  dsimp only
  rw [zero_mul, zero_sub]
  exact max_eq_left (neg_nonpos.mpr ht)

end Stratum.Universal.ClaustrocorticalSalienceInvariants
