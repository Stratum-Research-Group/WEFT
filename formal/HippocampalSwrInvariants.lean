import Mathlib

/-!
  # Formal Verification of HippocampalSwrInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Hippocampal sharp-wave ripple (SWR, 150–250 Hz) memory consolidation:
  time-compressed replay speedup factor `v_replay / v_behav`,
  synaptic tagging & capture consolidation gain, and ripple-band energy bounds.
-/

namespace Stratum.Universal.HippocampalSwrInvariants

/-- Time-compressed replay speedup ratio `speed_replay / speed_behavior`. -/
noncomputable def replayCompressionFactor (vReplay vBehavior : ℝ) : ℝ :=
  vReplay / vBehavior

/-- Synaptic consolidation weight update `w_{t+1} = (1 - γ) w_t + γ w_tag` during SWR. -/
def swrConsolidationStep (w wTag gamma : ℝ) : ℝ :=
  (1 - gamma) * w + gamma * wTag

theorem replayCompression_gt_one {vReplay vBehavior : ℝ}
    (hb : 0 < vBehavior) (hfast : vBehavior < vReplay) :
    1 < replayCompressionFactor vReplay vBehavior := by
  unfold replayCompressionFactor
  exact (one_lt_div hb).mpr hfast

theorem swrConsolidationStep_bounded {w wTag gamma lo hi : ℝ}
    (hg0 : 0 ≤ gamma) (hg1 : gamma ≤ 1)
    (hw : lo ≤ w ∧ w ≤ hi) (ht : lo ≤ wTag ∧ wTag ≤ hi) :
    lo ≤ swrConsolidationStep w wTag gamma ∧ swrConsolidationStep w wTag gamma ≤ hi := by
  unfold swrConsolidationStep
  have h1g : 0 ≤ 1 - gamma := sub_nonneg.mpr hg1
  constructor
  · nlinarith [hw.1, ht.1]
  · nlinarith [hw.2, ht.2]

theorem swr_ripple_band_positive {f : ℝ} (hf : 150 ≤ f ∧ f ≤ 250) :
    0 < f := by
  linarith [hf.1]

theorem swr_error_contraction {w wTag gamma : ℝ} (hg0 : 0 ≤ gamma) (hg1 : gamma ≤ 1) :
    |swrConsolidationStep w wTag gamma - wTag| ≤ |w - wTag| := by
  unfold swrConsolidationStep
  have heq : (1 - gamma) * w + gamma * wTag - wTag = (1 - gamma) * (w - wTag) := by ring
  rw [heq, abs_mul, abs_of_nonneg (sub_nonneg.mpr hg1)]
  exact mul_le_of_le_one_left (abs_nonneg _) (by linarith)

end Stratum.Universal.HippocampalSwrInvariants
