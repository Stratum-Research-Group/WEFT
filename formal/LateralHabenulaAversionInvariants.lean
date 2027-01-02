import Mathlib

/-!
  # Formal Verification of LateralHabenulaAversionInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Lateral habenula (LHb) reward-prediction-error (RPE) aversion encoding:
  negative RPE (`reward < expected`) excites LHb → RMTg → suppresses VTA
  dopamine firing, while positive RPE suppresses LHb.
-/

namespace Stratum.Universal.LateralHabenulaAversionInvariants

/-- LHb aversion firing rate driven by negative reward prediction error `max 0 (expected - reward)`. -/
def lhbAversionRate (baseRate gain expected reward : ℝ) : ℝ :=
  baseRate + gain * max 0 (expected - reward)

/-- VTA dopamine rate suppressed by RMTg/LHb GABAergic inhibition `max 0 (vtaDrive - w * lhb)`. -/
def vtaDopamineRate (vtaDrive wInhib lhbRate : ℝ) : ℝ :=
  max 0 (vtaDrive - wInhib * lhbRate)

theorem disappointment_excites_lhb {baseRate gain expected reward : ℝ}
    (hg : 0 < gain) (hdisappoint : reward < expected) :
    baseRate < lhbAversionRate baseRate gain expected reward := by
  unfold lhbAversionRate
  have hpos : 0 < max 0 (expected - reward) := lt_max_of_lt_right (sub_pos.mpr hdisappoint)
  nlinarith

theorem expected_reward_keeps_baseline (baseRate gain reward : ℝ) :
    lhbAversionRate baseRate gain reward reward = baseRate := by
  unfold lhbAversionRate
  simp

theorem lhb_excitation_suppresses_vta (vtaDrive wInhib : ℝ) (hw : 0 ≤ wInhib)
    {r₁ r₂ : ℝ} (hr : r₁ ≤ r₂) :
    vtaDopamineRate vtaDrive wInhib r₂ ≤ vtaDopamineRate vtaDrive wInhib r₁ := by
  unfold vtaDopamineRate
  exact max_le_max_left 0 (by nlinarith)

theorem vtaDopamineRate_nonneg (vtaDrive wInhib lhbRate : ℝ) :
    0 ≤ vtaDopamineRate vtaDrive wInhib lhbRate :=
  le_max_left 0 _

end Stratum.Universal.LateralHabenulaAversionInvariants
