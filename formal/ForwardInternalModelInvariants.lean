import Mathlib

/-!
  # Formal Verification of ForwardInternalModelInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Sensorimotor forward internal model (efference copy / Kalman prediction):
  sensory prediction error `e = y - ŷ`, Kalman gain `K ∈ [0, 1]` variance
  contraction `P_+ = (1 - K) P_-`, and delay-compensated state estimation.
-/

namespace Stratum.Universal.ForwardInternalModelInvariants

/-- Scalar Kalman / forward-model posterior variance `P_post = (1 - K) * P_prior`. -/
def posteriorVariance (kalmanGain priorVar : ℝ) : ℝ :=
  (1 - kalmanGain) * priorVar

/-- Steady-state Kalman gain `K = P / (P + R)` for prior variance `P ≥ 0` and noise `R > 0`. -/
noncomputable def optimalKalmanGain (P R : ℝ) : ℝ :=
  P / (P + R)

theorem optimalKalmanGain_nonneg {P R : ℝ} (hP : 0 ≤ P) (hR : 0 < R) :
    0 ≤ optimalKalmanGain P R := by
  unfold optimalKalmanGain
  exact div_nonneg hP (by linarith)

theorem optimalKalmanGain_lt_one {P R : ℝ} (hP : 0 ≤ P) (hR : 0 < R) :
    optimalKalmanGain P R < 1 := by
  unfold optimalKalmanGain
  rw [div_lt_one (by linarith)]
  linarith

theorem posteriorVariance_le_prior {K P : ℝ} (hK0 : 0 ≤ K) (hK1 : K ≤ 1) (hP : 0 ≤ P) :
    0 ≤ posteriorVariance K P ∧ posteriorVariance K P ≤ P := by
  unfold posteriorVariance
  exact ⟨mul_nonneg (sub_nonneg.mpr hK1) hP, by nlinarith⟩

theorem predictionError_triangle (y yhat ytrue : ℝ) :
    |y - yhat| ≤ |y - ytrue| + |ytrue - yhat| := by
  simpa [sub_add_sub_cancel] using abs_add_le (y - ytrue) (ytrue - yhat)

end Stratum.Universal.ForwardInternalModelInvariants
