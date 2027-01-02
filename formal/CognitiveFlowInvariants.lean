import Mathlib

/-!
  # Formal Verification of CognitiveFlowInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Csikszentmihalyi challenge-skill balance, cognitive load capacity bounds,
  and attentional flow-channel optimality.
-/

namespace Stratum.Universal.CognitiveFlowInvariants

/-- Cognitive task state with task demand `D`, agent skill `S`, and working-memory capacity `C`. -/
structure CognitiveState where
  challenge : ℝ
  skill : ℝ
  capacity : ℝ
  cap_pos : 0 < capacity

/-- Challenge-skill mismatch penalty `(challenge - skill)²`. -/
def flowMismatch (st : CognitiveState) : ℝ :=
  (st.challenge - st.skill) ^ 2

/-- Normalized cognitive load ratio `challenge / capacity`. -/
noncomputable def loadRatio (st : CognitiveState) : ℝ :=
  st.challenge / st.capacity

theorem flowMismatch_nonneg (st : CognitiveState) :
    0 ≤ flowMismatch st :=
  sq_nonneg _

theorem flowMismatch_zero_iff_balanced (st : CognitiveState) :
    flowMismatch st = 0 ↔ st.challenge = st.skill := by
  unfold flowMismatch
  rw [sq_eq_zero_iff, sub_eq_zero]

theorem loadRatio_le_one_within_capacity (st : CognitiveState)
    (h : st.challenge ≤ st.capacity) :
    loadRatio st ≤ 1 := by
  unfold loadRatio
  exact (div_le_one st.cap_pos).mpr h

theorem flow_channel_symmetric (c s cap : ℝ) (hcap : 0 < cap) :
    flowMismatch ⟨c, s, cap, hcap⟩ = flowMismatch ⟨s, c, cap, hcap⟩ := by
  unfold flowMismatch
  dsimp only
  ring

end Stratum.Universal.CognitiveFlowInvariants
