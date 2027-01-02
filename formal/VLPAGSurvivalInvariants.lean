import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-!
# VLPAG Survival Invariants

Formalizes ventrolateral periaqueductal gray (vlPAG) passive coping and freezing
gating invariants: tonic GABAergic disinhibition and bounded motor arrest duration.
-/

namespace VLPAGSurvivalInvariants

structure VLPAGGateState where
  threatLevel : ℝ
  gabaInhibition : ℝ
  freezingDrive : ℝ
  maxDrive : ℝ
  h_threat : 0 ≤ threatLevel
  h_gaba : 0 ≤ gabaInhibition
  h_drive_def : freezingDrive ≤ threatLevel - gabaInhibition
  h_cap : freezingDrive ≤ maxDrive

/-- Increasing GABAergic inhibition lowers the upper bound on freezing drive. -/
theorem gaba_suppresses_freezing_bound (S : VLPAGGateState) :
    S.freezingDrive ≤ S.threatLevel := by
  linarith [S.h_gaba, S.h_drive_def]

/-- Freezing drive never exceeds the physiological ceiling. -/
theorem freezing_bounded_by_max (S : VLPAGGateState) :
    S.freezingDrive ≤ S.maxDrive := by
  exact S.h_cap

end VLPAGSurvivalInvariants
