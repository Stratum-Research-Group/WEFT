import Mathlib

/-!
  # Formal Verification of SpinalReciprocalInhibitionInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Ia-inhibitory interneuron spinal reciprocal inhibition:
  agonist excitation co-activates Ia interneurons to suppress antagonist
  alpha motoneurons `r_ant = max 0 (drive_ant - w_Ia * r_ag)`, preventing
  antagonist co-contraction lockup.
-/

namespace Stratum.Universal.SpinalReciprocalInhibitionInvariants

/-- Antagonist motoneuron firing rate under Ia reciprocal inhibition. -/
def antagonistRate (antDrive wIa agonistRate : ℝ) : ℝ :=
  max 0 (antDrive - wIa * agonistRate)

theorem antagonistRate_nonneg (antDrive wIa agonistRate : ℝ) :
    0 ≤ antagonistRate antDrive wIa agonistRate :=
  le_max_left 0 _

theorem agonist_activation_suppresses_antagonist (antDrive wIa : ℝ) (hw : 0 ≤ wIa)
    {ag₁ ag₂ : ℝ} (h : ag₁ ≤ ag₂) :
    antagonistRate antDrive wIa ag₂ ≤ antagonistRate antDrive wIa ag₁ := by
  unfold antagonistRate
  exact max_le_max_left 0 (by nlinarith)

theorem strong_agonist_silences_antagonist {antDrive wIa agonistRate : ℝ}
    (h : antDrive ≤ wIa * agonistRate) :
    antagonistRate antDrive wIa agonistRate = 0 := by
  unfold antagonistRate
  exact max_eq_left (sub_nonpos.mpr h)

theorem zero_inhibition_preserves_drive {antDrive : ℝ} (hd : 0 ≤ antDrive) :
    antagonistRate antDrive 0 0 = antDrive := by
  unfold antagonistRate
  simp [hd]

end Stratum.Universal.SpinalReciprocalInhibitionInvariants
