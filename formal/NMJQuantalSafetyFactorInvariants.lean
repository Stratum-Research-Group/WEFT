import Mathlib

/-!
  # Formal Verification of NMJQuantalSafetyFactorInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Neuromuscular junction (NMJ) quantal transmission safety factor:
  end-plate potential `EPP = m * q * R_in`, safety factor `SF = EPP / V_thresh`,
  reliable action-potential transmission `SF > 1`, and myasthenic margin loss.
-/

namespace Stratum.Universal.NMJQuantalSafetyFactorInvariants

/-- NMJ end-plate potential `EPP = quantalContent * quantalSize * inputResistance`. -/
def endPlatePotential (quantalContent quantalSize rIn : ℝ) : ℝ :=
  quantalContent * quantalSize * rIn

/-- NMJ transmission safety factor `SF = EPP / thresholdDepolarization`. -/
noncomputable def nmjSafetyFactor (epp vThresh : ℝ) : ℝ :=
  epp / vThresh

theorem reliable_transmission_iff_epp_gt_thresh {epp vThresh : ℝ} (hv : 0 < vThresh) :
    1 < nmjSafetyFactor epp vThresh ↔ vThresh < epp := by
  unfold nmjSafetyFactor
  exact one_lt_div hv

theorem endPlatePotential_nonneg {m q rIn : ℝ} (hm : 0 ≤ m) (hq : 0 ≤ q) (hr : 0 ≤ rIn) :
    0 ≤ endPlatePotential m q rIn := by
  unfold endPlatePotential
  exact mul_nonneg (mul_nonneg hm hq) hr

theorem receptor_loss_reduces_safety_factor {m q₁ q₂ rIn vThresh : ℝ}
    (hm : 0 ≤ m) (hr : 0 ≤ rIn) (hv : 0 < vThresh) (hq : q₁ ≤ q₂) :
    nmjSafetyFactor (endPlatePotential m q₁ rIn) vThresh ≤
      nmjSafetyFactor (endPlatePotential m q₂ rIn) vThresh := by
  unfold nmjSafetyFactor endPlatePotential
  apply div_le_div_of_nonneg_right _ (le_of_lt hv)
  exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hq hm) hr

theorem quantal_content_binomial_mean_nonneg {n : ℕ} {p : ℝ} (hp : 0 ≤ p) :
    0 ≤ (n : ℝ) * p :=
  mul_nonneg (Nat.cast_nonneg n) hp

end Stratum.Universal.NMJQuantalSafetyFactorInvariants
