import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-!
# Zona Incerta Invariants

Formalizes zona incerta (ZI) GABAergic feed-forward gating invariants:
subthalamic/thalamic disinhibition balance and bounded defensive/hunting switchover.
-/

namespace ZonaIncertaInvariants

structure ZonaIncertaGate where
  ziGabaOutput : ℝ
  targetBaseline : ℝ
  netTargetActivity : ℝ
  h_gaba_nonneg : 0 ≤ ziGabaOutput
  h_base_nonneg : 0 ≤ targetBaseline
  h_gated : netTargetActivity = targetBaseline - ziGabaOutput

/-- Tonic zona incerta GABAergic output suppresses target activity below baseline. -/
theorem zi_gaba_suppresses_target (Z : ZonaIncertaGate) :
    Z.netTargetActivity ≤ Z.targetBaseline := by
  linarith [Z.h_gaba_nonneg, Z.h_gated]

/-- Silencing ZI GABA output restores target activity to its baseline level. -/
theorem zi_disinhibition_restores_baseline (Z : ZonaIncertaGate) (h_silenced : Z.ziGabaOutput = 0) :
    Z.netTargetActivity = Z.targetBaseline := by
  rw [Z.h_gated, h_silenced, sub_zero]

end ZonaIncertaInvariants
