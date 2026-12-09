import Mathlib

/-!
  # Formal Verification of PPNLocomotorGatingInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  PPN locomotor gating under SNr/GPi basal-ganglia inhibition:
  gait initiation threshold `MLR_drive > w_SNr * r_SNr`,
  Parkinsonian freezing-of-gait under excessive pallidal inhibition,
  and cholinergic PPN arousal gain.
-/

namespace Stratum.Universal.PPNLocomotorGatingInvariants

/-- PPN locomotor gate output `max 0 (mlrDrive - wSNr * rSNr)`. -/
def ppnGateOutput (mlrDrive wSNr rSNr : ℝ) : ℝ :=
  max 0 (mlrDrive - wSNr * rSNr)

theorem ppnGateOutput_nonneg (mlrDrive wSNr rSNr : ℝ) :
    0 ≤ ppnGateOutput mlrDrive wSNr rSNr :=
  le_max_left 0 _

theorem excessive_snr_causes_freezing {mlrDrive wSNr rSNr : ℝ}
    (hfreeze : mlrDrive ≤ wSNr * rSNr) :
    ppnGateOutput mlrDrive wSNr rSNr = 0 := by
  unfold ppnGateOutput
  exact max_eq_left (sub_nonpos.mpr hfreeze)

theorem d1_disinhibition_restores_gait {mlrDrive wSNr rSNr : ℝ}
    (hgo : wSNr * rSNr < mlrDrive) :
    0 < ppnGateOutput mlrDrive wSNr rSNr := by
  unfold ppnGateOutput
  exact lt_max_of_lt_right (sub_pos.mpr hgo)

theorem ppn_cholinergic_gain_monotone (wSNr rSNr : ℝ) {d₁ d₂ : ℝ} (hd : d₁ ≤ d₂) :
    ppnGateOutput d₁ wSNr rSNr ≤ ppnGateOutput d₂ wSNr rSNr := by
  unfold ppnGateOutput
  exact max_le_max_left 0 (by linarith)

end Stratum.Universal.PPNLocomotorGatingInvariants
