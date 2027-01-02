import Mathlib

/-!
  # Formal Verification of NigrothalamicGateInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Substantia nigra pars reticulata (SNr) nigrothalamic tonic-inhibition gate:
  baseline SNr firing suppresses ventromedial thalamus; striatal D1-MSN
  inhibition of SNr disinhibits thalamocortical motor/action initiation.
-/

namespace Stratum.Universal.NigrothalamicGateInvariants

/-- SNr output firing rate `r_SNr = max 0 (r_tonic - w_D1 * r_D1)`. -/
def snrRate (rTonic wD1 rD1 : ℝ) : ℝ :=
  max 0 (rTonic - wD1 * rD1)

/-- Thalamic relay rate under SNr inhibition `r_Thal = max 0 (drive - w_SNr * r_SNr)`. -/
def thalamicGateOutput (drive wSNr rSNr : ℝ) : ℝ :=
  max 0 (drive - wSNr * rSNr)

theorem snrRate_nonneg (rTonic wD1 rD1 : ℝ) :
    0 ≤ snrRate rTonic wD1 rD1 :=
  le_max_left 0 _

theorem thalamicGateOutput_nonneg (drive wSNr rSNr : ℝ) :
    0 ≤ thalamicGateOutput drive wSNr rSNr :=
  le_max_left 0 _

theorem d1_burst_disinhibits_thalamus (drive wSNr rTonic wD1 : ℝ)
    (hws : 0 ≤ wSNr) (hwd : 0 ≤ wD1) {rD1_low rD1_high : ℝ} (h : rD1_low ≤ rD1_high) :
    thalamicGateOutput drive wSNr (snrRate rTonic wD1 rD1_low) ≤
      thalamicGateOutput drive wSNr (snrRate rTonic wD1 rD1_high) := by
  unfold thalamicGateOutput snrRate
  have hsnr : max 0 (rTonic - wD1 * rD1_high) ≤ max 0 (rTonic - wD1 * rD1_low) :=
    max_le_max_left 0 (by nlinarith)
  exact max_le_max_left 0 (by nlinarith)

theorem strong_tonic_snr_closes_gate {drive wSNr rSNr : ℝ} (h : drive ≤ wSNr * rSNr) :
    thalamicGateOutput drive wSNr rSNr = 0 := by
  unfold thalamicGateOutput
  exact max_eq_left (sub_nonpos.mpr h)

end Stratum.Universal.NigrothalamicGateInvariants
