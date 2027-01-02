import Mathlib

/-!
  # Formal Verification of CascadeDraftInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of cascaded speculative drafting:
  guaranteed minimum progress (`accepted + 1`), upper bound on verified
  tokens, acceptance-rate normalization in `[0, 1]`, and latency monotonicity.
-/

namespace Stratum.Universal.CascadeDraftInvariants

/-- Outcome of a single speculative cascade verification round. -/
structure CascadeStage where
  draftLen : ℕ
  accepted : ℕ
  h_acc : accepted ≤ draftLen

/-- Total tokens emitted by a cascade round: `accepted` draft tokens plus 1 target token. -/
def cascadeVerifiedTokens (s : CascadeStage) : ℕ :=
  s.accepted + 1

/-- Normalized draft acceptance rate in `[0, 1]`. -/
noncomputable def cascadeAcceptanceRate (s : CascadeStage) : ℝ :=
  if s.draftLen = 0 then 1 else (s.accepted : ℝ) / (s.draftLen : ℝ)

/-- Total cascade round latency for `k` draft steps followed by 1 target verification. -/
def cascadeExpectedLatency (tDraft tVerify : ℝ) (k : ℕ) : ℝ :=
  (k : ℝ) * tDraft + tVerify

/-- Every cascade round emits at least 1 verified token. -/
theorem cascade_verified_at_least_one (s : CascadeStage) :
    1 ≤ cascadeVerifiedTokens s := by
  unfold cascadeVerifiedTokens
  exact Nat.le_add_left 1 s.accepted

/-- Verified tokens per round never exceed `draftLen + 1`. -/
theorem cascade_verified_le_draft_plus_one (s : CascadeStage) :
    cascadeVerifiedTokens s ≤ s.draftLen + 1 :=
  Nat.add_le_add_right s.h_acc 1

/-- Acceptance rate is always bounded in `[0, 1]`. -/
theorem cascade_acceptance_rate_bounds (s : CascadeStage) :
    0 ≤ cascadeAcceptanceRate s ∧ cascadeAcceptanceRate s ≤ 1 := by
  unfold cascadeAcceptanceRate
  split_ifs with h0
  · norm_num
  · have hpos : (0 : ℝ) < (s.draftLen : ℝ) := by
      exact_mod_cast Nat.pos_of_ne_zero h0
    constructor
    · exact div_nonneg (Nat.cast_nonneg s.accepted) (le_of_lt hpos)
    · rw [div_le_one hpos]
      exact_mod_cast s.h_acc

/-- Cascade round latency is monotonically non-decreasing in draft depth `k` when `0 ≤ tDraft`. -/
theorem cascade_latency_mono_depth (tDraft tVerify : ℝ) (h_td : 0 ≤ tDraft)
    {k₁ k₂ : ℕ} (hk : k₁ ≤ k₂) :
    cascadeExpectedLatency tDraft tVerify k₁ ≤ cascadeExpectedLatency tDraft tVerify k₂ := by
  unfold cascadeExpectedLatency
  have hk' : (k₁ : ℝ) ≤ (k₂ : ℝ) := by exact_mod_cast hk
  exact add_le_add (mul_le_mul_of_nonneg_right hk' h_td) le_rfl

end Stratum.Universal.CascadeDraftInvariants
