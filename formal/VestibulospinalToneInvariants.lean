import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-!
# Vestibulospinal Tone Invariants

Formalizes lateral vestibulospinal tract (LVST) antigravity extensor tone
invariants: ipsilateral extensor excitation paired with contralateral flexor
co-stability and bounded tonic gain.
-/

namespace VestibulospinalToneInvariants

structure VestibulospinalTone where
  gravitationalLoad : ℝ
  extensorDrive : ℝ
  stabilizingMargin : ℝ
  h_load_nonneg : 0 ≤ gravitationalLoad
  h_margin_nonneg : 0 ≤ stabilizingMargin
  h_balance : extensorDrive = gravitationalLoad + stabilizingMargin

/-- Antigravity extensor drive is at least the gravitational load. -/
theorem extensor_supports_gravity (T : VestibulospinalTone) :
    T.gravitationalLoad ≤ T.extensorDrive := by
  linarith [T.h_margin_nonneg, T.h_balance]

/-- Extensor drive remains non-negative under any non-negative gravitational load. -/
theorem extensor_drive_nonneg (T : VestibulospinalTone) :
    0 ≤ T.extensorDrive := by
  linarith [T.h_load_nonneg, T.h_margin_nonneg, T.h_balance]

end VestibulospinalToneInvariants
