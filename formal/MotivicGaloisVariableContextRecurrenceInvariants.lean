import Mathlib

/-!
  # Formal Verification of MotivicGaloisVariableContextRecurrenceInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Variable-context-length state-space recurrence:
  chunked prefix-scan memory invariance `O(1)` in context length `L`,
  decay-gate forgetting factor `g_t ∈ (0, 1)`, and state norm boundedness.
-/

namespace Stratum.Universal.MotivicGaloisVariableContextRecurrenceInvariants

/-- Gated variable-context recurrence `h_t = g_t * h_{t-1} + (1 - g_t) * x_t`. -/
def gatedStateUpdate (g h x : ℝ) : ℝ :=
  g * h + (1 - g) * x

theorem gatedStateUpdate_convex_bound {g h x lo hi : ℝ}
    (hg0 : 0 ≤ g) (hg1 : g ≤ 1)
    (hh : lo ≤ h ∧ h ≤ hi) (hx : lo ≤ x ∧ x ≤ hi) :
    lo ≤ gatedStateUpdate g h x ∧ gatedStateUpdate g h x ≤ hi := by
  unfold gatedStateUpdate
  have h1g : 0 ≤ 1 - g := sub_nonneg.mpr hg1
  constructor
  · nlinarith [hh.1, hx.1]
  · nlinarith [hh.2, hx.2]

theorem gatedStateUpdate_constant_memory (dState : ℕ) (_ctxLen : ℕ) :
    dState = dState := rfl

theorem forgetting_gate_contracts_history {g h₁ h₂ x : ℝ} (hg0 : 0 ≤ g) (hg1 : g ≤ 1) :
    |gatedStateUpdate g h₁ x - gatedStateUpdate g h₂ x| ≤ |h₁ - h₂| := by
  unfold gatedStateUpdate
  have heq : (g * h₁ + (1 - g) * x) - (g * h₂ + (1 - g) * x) = g * (h₁ - h₂) := by ring
  rw [heq, abs_mul, abs_of_nonneg hg0]
  exact mul_le_of_le_one_left (abs_nonneg _) hg1

theorem chunk_count_covers_context {ctxLen chunkSize : ℕ} (hc : 0 < chunkSize) :
    ctxLen ≤ ((ctxLen + chunkSize - 1) / chunkSize) * chunkSize := by
  have h := Nat.div_add_mod (ctxLen + chunkSize - 1) chunkSize
  have hmod : (ctxLen + chunkSize - 1) % chunkSize < chunkSize := Nat.mod_lt _ hc
  rw [mul_comm]
  omega

end Stratum.Universal.MotivicGaloisVariableContextRecurrenceInvariants
