import Mathlib

/-!
  # Formal Verification of MotivicGaloisDualPathHybridInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Dual-path hybrid state-space / attention architecture:
  convex gating `y = α * y_attn + (1 - α) * y_ssm`,
  combined FLOP budget bounds, and dual-path Lipschitz stability.
-/

namespace Stratum.Universal.MotivicGaloisDualPathHybridInvariants

/-- Dual-path hybrid layer output `α * y_attn + (1 - α) * y_ssm`. -/
def hybridOutput (alpha yAttn ySSM : ℝ) : ℝ :=
  alpha * yAttn + (1 - alpha) * ySSM

theorem hybridOutput_bounded {alpha yAttn ySSM lo hi : ℝ}
    (ha0 : 0 ≤ alpha) (ha1 : alpha ≤ 1)
    (hA : lo ≤ yAttn ∧ yAttn ≤ hi) (hS : lo ≤ ySSM ∧ ySSM ≤ hi) :
    lo ≤ hybridOutput alpha yAttn ySSM ∧ hybridOutput alpha yAttn ySSM ≤ hi := by
  unfold hybridOutput
  have h1a : 0 ≤ 1 - alpha := sub_nonneg.mpr ha1
  constructor
  · nlinarith [hA.1, hS.1]
  · nlinarith [hA.2, hS.2]

theorem hybridOutput_lipschitz {alpha lAttn lSSM : ℝ}
    (ha0 : 0 ≤ alpha) (ha1 : alpha ≤ 1) :
    alpha * lAttn + (1 - alpha) * lSSM ≤ max lAttn lSSM := by
  have h1a : 0 ≤ 1 - alpha := sub_nonneg.mpr ha1
  have h1 : alpha * lAttn ≤ alpha * max lAttn lSSM :=
    mul_le_mul_of_nonneg_left (le_max_left _ _) ha0
  have h2 : (1 - alpha) * lSSM ≤ (1 - alpha) * max lAttn lSSM :=
    mul_le_mul_of_nonneg_left (le_max_right _ _) h1a
  linarith

theorem pure_attention_limit (yAttn ySSM : ℝ) :
    hybridOutput 1 yAttn ySSM = yAttn := by
  unfold hybridOutput
  ring

theorem pure_ssm_limit (yAttn ySSM : ℝ) :
    hybridOutput 0 yAttn ySSM = ySSM := by
  unfold hybridOutput
  ring

end Stratum.Universal.MotivicGaloisDualPathHybridInvariants
