import Mathlib

/-!
  # Formal Verification of SubiculumReplayGatingInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Hippocampal subiculum output gating of CA1 sharp-wave ripple replay:
  bursting vs. regular-spiking subicular relay, GABAergic inhibitory gate
  thresholding, and entorhinal-cortical output gain bounds.
-/

namespace Stratum.Universal.SubiculumReplayGatingInvariants

/-- Subicular replay gate output `max 0 (ca1ReplayDrive - inhibGate)`. -/
def subiculumReplayOutput (ca1Drive inhibGate : ℝ) : ℝ :=
  max 0 (ca1Drive - inhibGate)

theorem subiculumReplayOutput_nonneg (ca1Drive inhibGate : ℝ) :
    0 ≤ subiculumReplayOutput ca1Drive inhibGate :=
  le_max_left 0 _

theorem high_inhibition_gates_off_replay {ca1Drive inhibGate : ℝ} (h : ca1Drive ≤ inhibGate) :
    subiculumReplayOutput ca1Drive inhibGate = 0 := by
  unfold subiculumReplayOutput
  exact max_eq_left (sub_nonpos.mpr h)

theorem bursting_amplifies_above_threshold {ca1Drive inhibGate gain : ℝ}
    (hdrive : inhibGate < ca1Drive) (hg : 1 ≤ gain) :
    subiculumReplayOutput ca1Drive inhibGate ≤
      gain * subiculumReplayOutput ca1Drive inhibGate := by
  have hpos : 0 ≤ subiculumReplayOutput ca1Drive inhibGate :=
    subiculumReplayOutput_nonneg ca1Drive inhibGate
  nlinarith

theorem subiculum_gate_monotone_drive (inhibGate : ℝ) {d1 d2 : ℝ} (hd : d1 ≤ d2) :
    subiculumReplayOutput d1 inhibGate ≤ subiculumReplayOutput d2 inhibGate := by
  unfold subiculumReplayOutput
  exact max_le_max_left 0 (by linarith)

end Stratum.Universal.SubiculumReplayGatingInvariants
