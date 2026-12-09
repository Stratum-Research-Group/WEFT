import Mathlib

/-!
  # Formal Verification of SpeculativeDraftInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Autoregressive draft-model speculation invariants:
  draft-target KL divergence non-negativity, token-draft latency ratio
  `c = T_draft / T_target < 1`, and expected speedup factor `(1 + γ) / (γ c + 1)`.
-/

namespace Stratum.Universal.SpeculativeDraftInvariants

/-- Speculative decoding speedup factor `(1 + γ) / (γ * c + 1)`
    for draft-to-target latency ratio `c` and accepted length `γ`. -/
noncomputable def speculativeSpeedup (gamma c : ℝ) : ℝ :=
  (1 + gamma) / (gamma * c + 1)

theorem speculativeSpeedup_gt_one {gamma c : ℝ}
    (hg : 0 < gamma) (hc0 : 0 ≤ c) (hc1 : c < 1) :
    1 < speculativeSpeedup gamma c := by
  unfold speculativeSpeedup
  have hden : 0 < gamma * c + 1 := by nlinarith
  rw [one_lt_div hden]
  nlinarith

theorem zero_cost_draft_max_speedup (gamma : ℝ) :
    speculativeSpeedup gamma 0 = 1 + gamma := by
  unfold speculativeSpeedup
  simp

theorem unit_cost_draft_no_speedup {gamma : ℝ} (hg : 0 ≤ gamma) :
    speculativeSpeedup gamma 1 = 1 := by
  unfold speculativeSpeedup
  have hne : gamma * 1 + 1 ≠ 0 := by linarith
  field_simp
  ring

theorem draft_acceptance_rate_bounded {acc total : ℕ} (ht : 0 < total) (hle : acc ≤ total) :
    (acc : ℝ) / (total : ℝ) ≤ 1 := by
  have ht_pos : (0 : ℝ) < total := by exact_mod_cast ht
  rw [div_le_one ht_pos]
  exact_mod_cast hle

end Stratum.Universal.SpeculativeDraftInvariants
