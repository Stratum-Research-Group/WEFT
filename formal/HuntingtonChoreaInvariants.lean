import Mathlib

/-!
  # Formal Verification of HuntingtonChoreaInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Huntington's disease striatal D2-MSN indirect-pathway degeneration model:
  loss of NoGo GPe suppression disinhibits thalamocortical motor drive,
  CAG repeat-length threshold `CAG ≥ 36` penetrance, and chorea gain bounds.
-/

namespace Stratum.Universal.HuntingtonChoreaInvariants

/-- Indirect-pathway motor gating model: reduced D2-MSN inhibition `w_D2`
    increases involuntary thalamocortical release `drive - w_D2 * r_D2`. -/
def thalamocorticalRelease (drive wD2 rD2 : ℝ) : ℝ :=
  max 0 (drive - wD2 * rD2)

theorem d2_loss_increases_release (drive rD2 : ℝ) (hr : 0 ≤ rD2)
    {wHealthy wDegenerated : ℝ} (hloss : wDegenerated ≤ wHealthy) :
    thalamocorticalRelease drive wHealthy rD2 ≤
      thalamocorticalRelease drive wDegenerated rD2 := by
  unfold thalamocorticalRelease
  exact max_le_max_left 0 (by nlinarith)

theorem cag_penetrance_threshold_monotone {cag : ℕ} (h : 40 ≤ cag) :
    36 ≤ cag := by
  omega

theorem thalamocorticalRelease_nonneg (drive wD2 rD2 : ℝ) :
    0 ≤ thalamocorticalRelease drive wD2 rD2 :=
  le_max_left 0 _

theorem vmat2_inhibition_attenuates_chorea {gain dopa₁ dopa₂ : ℝ}
    (hg : 0 ≤ gain) (hd : dopa₁ ≤ dopa₂) :
    gain * dopa₁ ≤ gain * dopa₂ :=
  mul_le_mul_of_nonneg_left hd hg

end Stratum.Universal.HuntingtonChoreaInvariants
