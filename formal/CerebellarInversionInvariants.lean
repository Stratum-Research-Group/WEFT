import Mathlib

/-!
  # Formal Verification of CerebellarInversionInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Cerebellar internal forward/inverse model cancellation:
  motor command error bounds when an inverse model approximates `P⁻¹`.
-/

namespace Stratum.Universal.CerebellarInversionInvariants

/-- Linearized plant gain `P > 0` and cerebellar inverse model gain `M_inv`. -/
structure InverseModelLoop where
  plantGain : ℝ
  inverseGain : ℝ
  plant_pos : 0 < plantGain

/-- Residual tracking error `|1 - P * M_inv| * |r_des|` for desired trajectory `r_des`. -/
def trackingError (loop : InverseModelLoop) (rDes : ℝ) : ℝ :=
  |1 - loop.plantGain * loop.inverseGain| * |rDes|

theorem exact_inverse_zero_error (P : ℝ) (hP : 0 < P) (rDes : ℝ) :
    trackingError ⟨P, P⁻¹, hP⟩ rDes = 0 := by
  unfold trackingError
  dsimp only
  rw [mul_inv_cancel₀ (ne_of_gt hP)]
  simp

theorem trackingError_nonneg (loop : InverseModelLoop) (rDes : ℝ) :
    0 ≤ trackingError loop rDes := by
  unfold trackingError
  exact mul_nonneg (abs_nonneg _) (abs_nonneg _)

theorem inversion_contraction {eps rDes : ℝ} (heps0 : 0 ≤ eps) (heps1 : eps < 1) (hr : 0 < |rDes|) :
    eps * |rDes| < |rDes| := by
  nlinarith

theorem feedback_plus_feedforward_residual {e_fb e_ff : ℝ} :
    |e_fb + e_ff| ≤ |e_fb| + |e_ff| :=
  abs_add_le e_fb e_ff

end Stratum.Universal.CerebellarInversionInvariants
