import Mathlib

/-!
  # Formal Verification of ActiveInferenceInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of active-inference inference loops:
  monotonic forward stage progression, precision-weighted variational free
  energy ordering, and bounded prediction-error suppression.
-/

namespace Stratum.Universal.ActiveInferenceInvariants

/-- State of an active-inference step with stage counter, prediction error, and precision. -/
structure FreeEnergyState where
  stage : ℕ
  predictionError : ℝ
  precision : ℝ
  h_err : 0 ≤ predictionError
  h_prec : 0 < precision

/-- Advance the active-inference loop by one forward stage with updated error. -/
def advanceStage (s : FreeEnergyState) (newErr : ℝ) (h_newErr : 0 ≤ newErr) : FreeEnergyState where
  stage := s.stage + 1
  predictionError := newErr
  precision := s.precision
  h_err := h_newErr
  h_prec := s.h_prec

/-- Precision-weighted variational free energy `complexity + precision * predictionError`. -/
def variationalFreeEnergy (s : FreeEnergyState) (complexity : ℝ) : ℝ :=
  complexity + s.precision * s.predictionError

/-- Gain-damped prediction error update `(1 - gain) * err`. -/
def suppressError (err gain : ℝ) : ℝ :=
  (1 - gain) * err

/-- Advancing the inference loop strictly increases the stage index. -/
theorem forward_stage_strictly_increasing (s : FreeEnergyState)
    (newErr : ℝ) (h_newErr : 0 ≤ newErr) :
    s.stage < (advanceStage s newErr h_newErr).stage := by
  unfold advanceStage
  exact Nat.lt_succ_self s.stage

/-- Each inference step advances the stage counter by exactly 1. -/
theorem step_advances (s : FreeEnergyState) (newErr : ℝ) (h_newErr : 0 ≤ newErr) :
    (advanceStage s newErr h_newErr).stage = s.stage + 1 := rfl

/-- Error suppression with gain in `[0, 1]` preserves non-negativity and contracts error. -/
theorem error_suppression_monotonic (err gain : ℝ)
    (h_err : 0 ≤ err) (hg0 : 0 ≤ gain) (hg1 : gain ≤ 1) :
    0 ≤ suppressError err gain ∧ suppressError err gain ≤ err := by
  unfold suppressError
  constructor
  · exact mul_nonneg (sub_nonneg.mpr hg1) h_err
  · have h_le_one : 1 - gain ≤ 1 := by linarith
    calc
      (1 - gain) * err ≤ 1 * err := mul_le_mul_of_nonneg_right h_le_one h_err
      _ = err := one_mul err

/-- Lower prediction error at equal precision yields lower variational free energy. -/
theorem free_energy_error_monotonic (s₁ s₂ : FreeEnergyState) (complexity : ℝ)
    (h_prec : s₁.precision = s₂.precision)
    (h_err : s₁.predictionError ≤ s₂.predictionError) :
    variationalFreeEnergy s₁ complexity ≤ variationalFreeEnergy s₂ complexity := by
  unfold variationalFreeEnergy
  rw [h_prec]
  exact add_le_add_right
    (mul_le_mul_of_nonneg_left h_err (le_of_lt s₂.h_prec)) complexity

end Stratum.Universal.ActiveInferenceInvariants
