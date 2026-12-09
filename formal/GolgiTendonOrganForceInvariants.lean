import Mathlib

/-!
  # Formal Verification of GolgiTendonOrganForceInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Golgi tendon organ (GTO) Ib autogenic inhibition: muscle tension sensing,
  force-feedback saturation, and spinal motoneuron protective unloading.
-/

namespace Stratum.Universal.GolgiTendonOrganForceInvariants

/-- GTO Ib afferent firing rate `r_Ib = gain * max 0 (F - F_thresh)`. -/
def gtoAfferentRate (gain force fThresh : ℝ) : ℝ :=
  gain * max 0 (force - fThresh)

/-- Autogenic-inhibited alpha motoneuron drive `max 0 (drive - w_Ib * r_Ib)`. -/
def inhibitedMotoneuronDrive (drive wIb rIb : ℝ) : ℝ :=
  max 0 (drive - wIb * rIb)

theorem gtoAfferentRate_nonneg {gain : ℝ} (hg : 0 ≤ gain) (force fThresh : ℝ) :
    0 ≤ gtoAfferentRate gain force fThresh := by
  unfold gtoAfferentRate
  exact mul_nonneg hg (le_max_left 0 _)

theorem gto_silent_below_threshold (gain force fThresh : ℝ) (h : force ≤ fThresh) :
    gtoAfferentRate gain force fThresh = 0 := by
  unfold gtoAfferentRate
  rw [max_eq_left (sub_nonpos.mpr h), mul_zero]

theorem autogenic_inhibition_reduces_drive (drive wIb : ℝ) (hw : 0 ≤ wIb)
    {r₁ r₂ : ℝ} (hr : r₁ ≤ r₂) :
    inhibitedMotoneuronDrive drive wIb r₂ ≤ inhibitedMotoneuronDrive drive wIb r₁ := by
  unfold inhibitedMotoneuronDrive
  exact max_le_max_left 0 (by nlinarith)

theorem gto_excess_force_monotone {gain f₁ f₂ fThresh : ℝ} (hg : 0 ≤ gain) (hf : f₁ ≤ f₂) :
    gtoAfferentRate gain f₁ fThresh ≤ gtoAfferentRate gain f₂ fThresh := by
  unfold gtoAfferentRate
  exact mul_le_mul_of_nonneg_left (max_le_max_left 0 (by linarith)) hg

end Stratum.Universal.GolgiTendonOrganForceInvariants
