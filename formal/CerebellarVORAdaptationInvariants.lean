import Mathlib

/-!
  # Formal Verification of CerebellarVORAdaptationInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Vestibulo-ocular reflex (VOR) gain adaptation: retinal slip minimization,
  optimal unity gain `g_VOR = 1`, and adaptive gain contraction.
-/

namespace Stratum.Universal.CerebellarVORAdaptationInvariants

/-- Retinal slip velocity `v_slip = (1 - g_VOR) * v_head` during head rotation. -/
def retinalSlip (gVOR vHead : ℝ) : ℝ :=
  (1 - gVOR) * vHead

/-- Adaptive VOR gain update `g_{t+1} = g_t + α * (1 - g_t)` toward target gain `1`. -/
def vorGainUpdate (gVOR alpha : ℝ) : ℝ :=
  gVOR + alpha * (1 - gVOR)

theorem unity_gain_zero_retinal_slip (vHead : ℝ) :
    retinalSlip 1 vHead = 0 := by
  unfold retinalSlip
  ring

theorem vorGainUpdate_error_contraction (gVOR alpha : ℝ) :
    1 - vorGainUpdate gVOR alpha = (1 - alpha) * (1 - gVOR) := by
  unfold vorGainUpdate
  ring

theorem vorGainUpdate_contracts_abs_error {gVOR alpha : ℝ}
    (ha0 : 0 ≤ alpha) (ha1 : alpha ≤ 1) :
    |1 - vorGainUpdate gVOR alpha| ≤ |1 - gVOR| := by
  rw [vorGainUpdate_error_contraction, abs_mul]
  have h_abs : |1 - alpha| ≤ 1 := abs_le.mpr ⟨by linarith, by linarith⟩
  calc |1 - alpha| * |1 - gVOR|
      ≤ 1 * |1 - gVOR| := mul_le_mul_of_nonneg_right h_abs (abs_nonneg _)
    _ = |1 - gVOR| := one_mul _

theorem retinalSlip_sq_bounded (gVOR vHead : ℝ) :
    (retinalSlip gVOR vHead) ^ 2 = (1 - gVOR) ^ 2 * vHead ^ 2 := by
  unfold retinalSlip
  ring

end Stratum.Universal.CerebellarVORAdaptationInvariants
