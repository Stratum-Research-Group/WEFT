import Mathlib

/-!
  # Formal Verification of VocabularyProjectionInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of vocabulary projection and logit stabilization:
  active-token vocabulary pruning operation counts, shift-invariance of logit
  ordering (argmax preservation), and non-positivity after max-subtraction.
-/

namespace Stratum.Universal.VocabularyProjectionInvariants

/-- Configuration for dense vs pruned output vocabulary projection. -/
structure VocabConfig where
  vocabSize : ℕ
  hiddenDim : ℕ
  activeVocab : ℕ
  h_active : activeVocab ≤ vocabSize

/-- Multiply-add count for full dense vocabulary projection. -/
def denseProjOps (cfg : VocabConfig) : ℕ :=
  cfg.vocabSize * cfg.hiddenDim

/-- Multiply-add count for active-subset pruned vocabulary projection. -/
def prunedProjOps (cfg : VocabConfig) : ℕ :=
  cfg.activeVocab * cfg.hiddenDim

/-- Numerically stabilized shifted logit `logits[i] - c`. -/
def logitShift {v : ℕ} (logits : Fin v → ℝ) (c : ℝ) (i : Fin v) : ℝ :=
  logits i - c

/-- Pruned vocabulary projection performs at most as many operations as dense projection. -/
theorem pruned_vocab_ops_le_dense (cfg : VocabConfig) :
    prunedProjOps cfg ≤ denseProjOps cfg := by
  unfold prunedProjOps denseProjOps
  exact Nat.mul_le_mul_right cfg.hiddenDim cfg.h_active

/-- Subtracting a constant `c` from all logits preserves pairwise ordering (argmax invariant). -/
theorem logitShift_preserves_order {v : ℕ} (logits : Fin v → ℝ) (c : ℝ) (i j : Fin v) :
    logits i ≤ logits j ↔ logitShift logits c i ≤ logitShift logits c j := by
  unfold logitShift
  constructor <;> intro h <;> linarith

/-- Subtracting an upper bound `m` renders every shifted logit non-positive (`≤ 0`). -/
theorem logitShift_max_nonpos {v : ℕ} (logits : Fin v → ℝ) (m : ℝ)
    (hm : ∀ i, logits i ≤ m) (i : Fin v) :
    logitShift logits m i ≤ 0 := by
  unfold logitShift
  linarith [hm i]

/-- Any token achieving the maximum logit `m` maps to exact `0` under max-subtraction. -/
theorem logitShift_argmax_zero {v : ℕ} (logits : Fin v → ℝ) (m : ℝ) (k : Fin v)
    (hk : logits k = m) :
    logitShift logits m k = 0 := by
  unfold logitShift
  linarith

end Stratum.Universal.VocabularyProjectionInvariants
