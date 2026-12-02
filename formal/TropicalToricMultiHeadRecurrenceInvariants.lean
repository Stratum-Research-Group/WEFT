import Mathlib

/-!
  # Formal Verification of TropicalToricMultiHeadRecurrenceInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of multi-head gated linear recurrences:
  per-head zero-input contraction, global L1 state contraction, L1 BIBO
  input-to-state stability, and zero-state pass-through identity.
-/

namespace Stratum.Universal.TropicalToricMultiHeadRecurrenceInvariants

/-- Multi-head linear recurrence with per-head contractive decay `decay[i] ∈ [0, 1]`. -/
structure MultiHeadRecurrence (H : ℕ) where
  decay : Fin H → ℝ
  h_decay : ∀ i, 0 ≤ decay i ∧ decay i ≤ 1

/-- Single recurrent step `state'[i] = decay[i] * state[i] + input[i]`. -/
def mhRecStep {H : ℕ} (r : MultiHeadRecurrence H) (state input : Fin H → ℝ) (i : Fin H) : ℝ :=
  r.decay i * state i + input i

/-- Zero-input recurrence contracts or preserves every head's state magnitude. -/
theorem mhRecStep_zero_input_contraction {H : ℕ} (r : MultiHeadRecurrence H)
    (state : Fin H → ℝ) (i : Fin H) :
    |mhRecStep r state (fun _ => 0) i| ≤ |state i| := by
  unfold mhRecStep
  simp only [add_zero, abs_mul, abs_of_nonneg (r.h_decay i).1]
  calc
    r.decay i * |state i| ≤ 1 * |state i| :=
      mul_le_mul_of_nonneg_right (r.h_decay i).2 (abs_nonneg (state i))
    _ = |state i| := one_mul _

/-- Zero-input recurrence contracts total L1 state norm across all `H` heads. -/
theorem mhRecStep_l1_contraction {H : ℕ} (r : MultiHeadRecurrence H) (state : Fin H → ℝ) :
    ∑ i : Fin H, |mhRecStep r state (fun _ => 0) i| ≤ ∑ i : Fin H, |state i| :=
  Finset.sum_le_sum fun i _ => mhRecStep_zero_input_contraction r state i

/-- Global L1 BIBO stability: `‖step‖₁ ≤ ‖state‖₁ + ‖input‖₁`. -/
theorem mhRecStep_bibo_l1 {H : ℕ} (r : MultiHeadRecurrence H) (state input : Fin H → ℝ) :
    ∑ i : Fin H, |mhRecStep r state input i| ≤
      (∑ i : Fin H, |state i|) + ∑ i : Fin H, |input i| := by
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  unfold mhRecStep
  calc
    |r.decay i * state i + input i|
        ≤ |r.decay i * state i| + |input i| := abs_add_le _ _
    _ = r.decay i * |state i| + |input i| := by
        rw [abs_mul, abs_of_nonneg (r.h_decay i).1]
    _ ≤ 1 * |state i| + |input i| :=
        add_le_add (mul_le_mul_of_nonneg_right (r.h_decay i).2 (abs_nonneg (state i))) le_rfl
    _ = |state i| + |input i| := by rw [one_mul]

/-- From a zero state, the recurrence outputs the input vector identically. -/
theorem mhRecStep_zero_state {H : ℕ} (r : MultiHeadRecurrence H) (input : Fin H → ℝ) (i : Fin H) :
    mhRecStep r (fun _ => 0) input i = input i := by
  unfold mhRecStep
  simp

end Stratum.Universal.TropicalToricMultiHeadRecurrenceInvariants
