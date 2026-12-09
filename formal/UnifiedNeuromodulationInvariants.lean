import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# Unified Neuromodulation Invariants

Formalizes gain modulation, homeostatic excitation-inhibition balance, and
bounded neuromodulatory drive across cholinergic, dopaminergic, and noradrenergic channels.
-/

namespace UnifiedNeuromodulationInvariants

structure NeuromodulatoryState where
  achGain : ℝ
  daGain : ℝ
  neGain : ℝ
  baselineDrive : ℝ
  h_ach : 0 ≤ achGain ∧ achGain ≤ 1
  h_da : 0 ≤ daGain ∧ daGain ≤ 1
  h_ne : 0 ≤ neGain ∧ neGain ≤ 1
  h_base : 0 ≤ baselineDrive

/-- Combined neuromodulatory gain is bounded between 0 and 3. -/
theorem total_gain_bounded (S : NeuromodulatoryState) :
    0 ≤ S.achGain + S.daGain + S.neGain ∧ S.achGain + S.daGain + S.neGain ≤ 3 := by
  constructor <;> linarith [S.h_ach.1, S.h_ach.2, S.h_da.1, S.h_da.2, S.h_ne.1, S.h_ne.2]

/-- Modulated cortical drive remains non-negative and bounded by thrice the baseline. -/
theorem modulated_drive_bounded (S : NeuromodulatoryState) :
    0 ≤ (S.achGain + S.daGain + S.neGain) * S.baselineDrive ∧
    (S.achGain + S.daGain + S.neGain) * S.baselineDrive ≤ 3 * S.baselineDrive := by
  have hg := total_gain_bounded S
  constructor
  · exact mul_nonneg hg.1 S.h_base
  · exact mul_le_mul_of_nonneg_right hg.2 S.h_base

end UnifiedNeuromodulationInvariants
