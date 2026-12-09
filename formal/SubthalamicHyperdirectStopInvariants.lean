import Mathlib

/-!
  # Formal Verification of SubthalamicHyperdirectStopInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Cortico-subthalamic (STN) hyperdirect pathway global motor-stop gating:
  fast `r_STN → r_SNr/GPi` excitation suppresses thalamocortical go-drive,
  horse-race stop-signal reaction time (SSRT) margin `t_stop < t_go`,
  and STN DBS desynchronization bounds.
-/

namespace Stratum.Universal.SubthalamicHyperdirectStopInvariants

/-- Net motor execution margin `goDrive - w_STN * r_STN`. -/
def motorExecutionMargin (goDrive wSTN rSTN : ℝ) : ℝ :=
  goDrive - wSTN * rSTN

/-- Horse-race stop-signal margin `t_go - (t_stop_cue + SSRT)`. -/
def ssrtRaceMargin (tGo tStopCue ssrt : ℝ) : ℝ :=
  tGo - (tStopCue + ssrt)

theorem hyperdirect_stn_burst_halts_action {goDrive wSTN rSTN : ℝ}
    (hstop : goDrive ≤ wSTN * rSTN) :
    motorExecutionMargin goDrive wSTN rSTN ≤ 0 :=
  sub_nonpos.mpr hstop

theorem early_stop_signal_wins_race {tGo tStopCue ssrt : ℝ}
    (hwin : tStopCue + ssrt < tGo) :
    0 < ssrtRaceMargin tGo tStopCue ssrt :=
  sub_pos.mpr hwin

theorem stn_excitation_reduces_go_margin (goDrive wSTN : ℝ) (hw : 0 ≤ wSTN)
    {r1 r2 : ℝ} (hr : r1 ≤ r2) :
    motorExecutionMargin goDrive wSTN r2 ≤ motorExecutionMargin goDrive wSTN r1 := by
  unfold motorExecutionMargin
  nlinarith

theorem stn_hyperdirect_faster_than_indirect {tHyper tIndirect : ℝ} (h : tHyper < tIndirect) :
    0 < tIndirect - tHyper :=
  sub_pos.mpr h

end Stratum.Universal.SubthalamicHyperdirectStopInvariants
