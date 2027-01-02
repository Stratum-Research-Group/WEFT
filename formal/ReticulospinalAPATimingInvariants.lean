import Mathlib

/-!
  # Formal Verification of ReticulospinalAPATimingInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Reticulospinal anticipatory postural adjustment (APA) timing:
  feedforward APA onset precedes focal movement (`t_APA < t_move`),
  lead-time margin `Δt = t_move - t_APA > 0`, and center-of-mass stability.
-/

namespace Stratum.Universal.ReticulospinalAPATimingInvariants

/-- Anticipatory postural adjustment lead-time margin `t_move - t_APA`. -/
def apaLeadTime (tMove tAPA : ℝ) : ℝ :=
  tMove - tAPA

theorem apa_precedes_focal_movement {tMove tAPA : ℝ} (h : tAPA < tMove) :
    0 < apaLeadTime tMove tAPA :=
  sub_pos.mpr h

theorem delayed_apa_reduces_lead_time (tMove : ℝ) {t1 t2 : ℝ} (ht : t1 ≤ t2) :
    apaLeadTime tMove t2 ≤ apaLeadTime tMove t1 := by
  unfold apaLeadTime
  linarith

theorem reticulospinal_conduction_delay_nonneg {dist vel : ℝ} (hd : 0 ≤ dist) (hv : 0 < vel) :
    0 ≤ dist / vel :=
  div_nonneg hd (le_of_lt hv)

theorem com_perturbation_compensated {pPert pAPA : ℝ} (h : |pPert - pAPA| ≤ |pPert|) :
    0 ≤ |pPert| - |pPert - pAPA| :=
  sub_nonneg.mpr h

end Stratum.Universal.ReticulospinalAPATimingInvariants
