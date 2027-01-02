import Mathlib

/-!
  # Formal Verification of CoSpeculativeLivenessInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of co-speculative decoding liveness:
  token conservation (`emitted + remaining`), strict progress (`remaining' < remaining`),
  strict output advance (`emitted < emitted'`), and bounded per-step gain.
-/

namespace Stratum.Universal.CoSpeculativeLivenessInvariants

/-- State of a co-speculative decoding loop. -/
structure SpecStepState where
  emittedTokens : ℕ
  remainingTokens : ℕ
  draftAccepted : ℕ

/-- Advance one co-speculative verify-and-emit step when `remainingTokens > 0`. -/
def advanceSpecStep (s : SpecStepState) (_h_rem : 0 < s.remainingTokens) : SpecStepState :=
  let step := min s.remainingTokens (1 + s.draftAccepted)
  { emittedTokens := s.emittedTokens + step
    remainingTokens := s.remainingTokens - step
    draftAccepted := s.draftAccepted }

/-- Total target token count (`emitted + remaining`) is conserved across every step. -/
theorem spec_step_conserves_total (s : SpecStepState) (h_rem : 0 < s.remainingTokens) :
    (advanceSpecStep s h_rem).emittedTokens + (advanceSpecStep s h_rem).remainingTokens =
      s.emittedTokens + s.remainingTokens := by
  unfold advanceSpecStep
  dsimp only
  have h_le : min s.remainingTokens (1 + s.draftAccepted) ≤ s.remainingTokens := min_le_left _ _
  omega

/-- Every co-speculative step strictly decreases `remainingTokens` (guaranteed termination). -/
theorem spec_step_strictly_progresses (s : SpecStepState) (h_rem : 0 < s.remainingTokens) :
    (advanceSpecStep s h_rem).remainingTokens < s.remainingTokens := by
  unfold advanceSpecStep
  dsimp only
  have h_pos : 0 < min s.remainingTokens (1 + s.draftAccepted) :=
    lt_min h_rem (by omega)
  omega

/-- Every co-speculative step strictly increases `emittedTokens`. -/
theorem spec_step_emits_positive (s : SpecStepState) (h_rem : 0 < s.remainingTokens) :
    s.emittedTokens < (advanceSpecStep s h_rem).emittedTokens := by
  unfold advanceSpecStep
  dsimp only
  have h_pos : 0 < min s.remainingTokens (1 + s.draftAccepted) :=
    lt_min h_rem (by omega)
  omega

/-- Emitted tokens in a single step never exceed `1 + draftAccepted`. -/
theorem spec_step_bounded_gain (s : SpecStepState) (h_rem : 0 < s.remainingTokens) :
    (advanceSpecStep s h_rem).emittedTokens - s.emittedTokens ≤ 1 + s.draftAccepted := by
  unfold advanceSpecStep
  dsimp only
  have h_le : min s.remainingTokens (1 + s.draftAccepted) ≤ 1 + s.draftAccepted := min_le_right _ _
  omega

end Stratum.Universal.CoSpeculativeLivenessInvariants
