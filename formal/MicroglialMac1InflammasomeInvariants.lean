import Mathlib

/-!
  # Formal Verification of MicroglialMac1InflammasomeInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Microglial Mac-1 (CR3/CD11b) / NOX2 / NLRP3 inflammasome neuroinflammation loop:
  ROS-driven IL-1β amplification, thresholded inflammasome activation,
  and anti-inflammatory damping contraction.
-/

namespace Stratum.Universal.MicroglialMac1InflammasomeInvariants

/-- Inflammasome activation drive `max 0 (rosLevel - threshold)` above redox threshold. -/
def inflammasomeDrive (rosLevel threshold : ℝ) : ℝ :=
  max 0 (rosLevel - threshold)

/-- Coupled Mac-1 → NOX2 → IL-1β positive feedback step with damping `γ ∈ [0, 1]`. -/
def neuroinflammationStep (level gamma drive : ℝ) : ℝ :=
  (1 - gamma) * level + drive

theorem inflammasomeDrive_nonneg (rosLevel threshold : ℝ) :
    0 ≤ inflammasomeDrive rosLevel threshold :=
  le_max_left 0 _

theorem below_redox_threshold_quiescent {rosLevel threshold : ℝ} (h : rosLevel ≤ threshold) :
    inflammasomeDrive rosLevel threshold = 0 := by
  unfold inflammasomeDrive
  exact max_eq_left (sub_nonpos.mpr h)

theorem quiescent_damping_contracts {level gamma : ℝ}
    (hl : 0 ≤ level) (hg0 : 0 ≤ gamma) (hg1 : gamma ≤ 1) :
    0 ≤ neuroinflammationStep level gamma 0 ∧
      neuroinflammationStep level gamma 0 ≤ level := by
  unfold neuroinflammationStep
  rw [add_zero]
  exact ⟨mul_nonneg (sub_nonneg.mpr hg1) hl, by nlinarith⟩

theorem ros_amplification_monotone (threshold : ℝ) {r₁ r₂ : ℝ} (h : r₁ ≤ r₂) :
    inflammasomeDrive r₁ threshold ≤ inflammasomeDrive r₂ threshold := by
  unfold inflammasomeDrive
  exact max_le_max_left 0 (by linarith)

end Stratum.Universal.MicroglialMac1InflammasomeInvariants
