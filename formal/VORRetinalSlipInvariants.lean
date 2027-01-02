import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# VOR Retinal Slip Invariants

Formalizes vestibulo-ocular reflex (VOR) gain adaptation invariants: retinal slip
equals head velocity minus eye velocity, and unity gain zeroes retinal slip.
-/

namespace VORRetinalSlipInvariants

structure VORState where
  headVelocity : ℝ
  vorGain : ℝ
  eyeVelocity : ℝ
  h_eye : eyeVelocity = -(vorGain * headVelocity)

def retinalSlip (V : VORState) : ℝ :=
  V.headVelocity + V.eyeVelocity

/-- At unity VOR gain (g = 1), retinal slip vanishes identically. -/
theorem unity_gain_zero_retinal_slip (V : VORState) (h_unity : V.vorGain = 1) :
    retinalSlip V = 0 := by
  unfold retinalSlip
  rw [V.h_eye, h_unity]
  ring

/-- Retinal slip magnitude equals |(1 - gain) * headVelocity|. -/
theorem retinal_slip_formula (V : VORState) :
    retinalSlip V = (1 - V.vorGain) * V.headVelocity := by
  unfold retinalSlip
  rw [V.h_eye]
  ring

end VORRetinalSlipInvariants
