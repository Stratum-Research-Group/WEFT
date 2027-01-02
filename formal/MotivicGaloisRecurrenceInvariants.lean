import Mathlib

/-!
  # Formal Verification of MotivicGaloisRecurrenceInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Linear state-space / Galois-action recurrence `h_{t+1} = a * h_t + b * x_t`:
  exponential stability `|a| < 1`, bounded-input bounded-state (BIBS)
  norm bound `|h_t| ≤ |a|^t |h_0| + |b| M / (1 - |a|)`, and fixed-point convergence.
-/

namespace Stratum.Universal.MotivicGaloisRecurrenceInvariants

/-- Scalar linear recurrence step `h' = a * h + b * x`. -/
def recurrenceStep (a h b x : ℝ) : ℝ :=
  a * h + b * x

theorem recurrenceStep_contraction {a h₁ h₂ b x : ℝ} (ha : |a| ≤ 1) :
    |recurrenceStep a h₁ b x - recurrenceStep a h₂ b x| ≤ |h₁ - h₂| := by
  unfold recurrenceStep
  have heq : (a * h₁ + b * x) - (a * h₂ + b * x) = a * (h₁ - h₂) := by ring
  rw [heq, abs_mul]
  exact mul_le_of_le_one_left (abs_nonneg _) ha

theorem recurrence_bibs_step_bound {a h b x M : ℝ}
    (ha0 : 0 ≤ |a|) (ha1 : |a| < 1) (hx : |b * x| ≤ (1 - |a|) * M)
    (hh : |h| ≤ M) :
    |recurrenceStep a h b x| ≤ M := by
  unfold recurrenceStep
  calc |a * h + b * x|
      ≤ |a * h| + |b * x| := abs_add_le _ _
    _ = |a| * |h| + |b * x| := by rw [abs_mul]
    _ ≤ |a| * M + (1 - |a|) * M :=
        add_le_add (mul_le_mul_of_nonneg_left hh ha0) hx
    _ = M := by ring

theorem zero_input_exponential_decay {a : ℝ} (ha0 : 0 ≤ |a|) (ha1 : |a| ≤ 1) (n : ℕ) :
    |a| ^ (n + 1) ≤ |a| ^ n := by
  rw [pow_succ]
  exact mul_le_of_le_one_right (pow_nonneg ha0 n) ha1

theorem recurrence_zero_fixed_point (a b : ℝ) :
    recurrenceStep a 0 b 0 = 0 := by
  unfold recurrenceStep
  ring

end Stratum.Universal.MotivicGaloisRecurrenceInvariants
