import Mathlib

/-!
  # Formal Verification of CorticothalamicFeedbackInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Corticothalamic layer-6 feedback loop: closed-loop gain stability `|g_CT * g_TC| < 1`,
  thalamic reticular nucleus (TRN) gating, and steady-state amplification.
-/

namespace Stratum.Universal.CorticothalamicFeedbackInvariants

/-- Closed-loop corticothalamic gain `1 / (1 - g_CT * g_TC)` for `g_CT * g_TC < 1`. -/
noncomputable def closedLoopGain (gCT gTC : ℝ) : ℝ :=
  1 / (1 - gCT * gTC)

/-- TRN-gated thalamic relay output `max 0 (sensory - trnInhib + feedback)`. -/
def thalamicRelay (sensory trnInhib feedback : ℝ) : ℝ :=
  max 0 (sensory - trnInhib + feedback)

theorem closedLoopGain_pos {gCT gTC : ℝ} (hstab : gCT * gTC < 1) :
    0 < closedLoopGain gCT gTC := by
  unfold closedLoopGain
  exact one_div_pos.mpr (sub_pos.mpr hstab)

theorem positive_feedback_amplifies {gCT gTC : ℝ} (hpos : 0 ≤ gCT * gTC) (hstab : gCT * gTC < 1) :
    1 ≤ closedLoopGain gCT gTC := by
  unfold closedLoopGain
  rw [one_le_div (sub_pos.mpr hstab)]
  linarith

theorem trn_inhibition_reduces_relay (sensory feedback : ℝ) {i₁ i₂ : ℝ} (h : i₁ ≤ i₂) :
    thalamicRelay sensory i₂ feedback ≤ thalamicRelay sensory i₁ feedback := by
  unfold thalamicRelay
  exact max_le_max_left 0 (by linarith)

theorem feedback_contraction_series {r : ℝ} (hr0 : 0 ≤ r) (hr1 : r < 1) (n : ℕ) :
    r ^ (n + 1) ≤ r ^ n := by
  rw [pow_succ]
  exact mul_le_of_le_one_right (pow_nonneg hr0 n) (le_of_lt hr1)

end Stratum.Universal.CorticothalamicFeedbackInvariants
