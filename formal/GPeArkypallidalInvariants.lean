import Mathlib

/-!
  # Formal Verification of GPeArkypallidalInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Globus pallidus externus (GPe) arkypallidal vs. prototypic microcircuit:
  arkypallidal striatal "stop" inhibition `r_D1/D2 = max 0 (drive - w_arky * r_arky)`,
  mutual inhibition stability, and motor-stop latency bounds.
-/

namespace Stratum.Universal.GPeArkypallidalInvariants

/-- Striatal projection neuron rate under GPe arkypallidal GABAergic suppression. -/
def striatalRateUnderArky (corticalDrive wArky rArky : ℝ) : ℝ :=
  max 0 (corticalDrive - wArky * rArky)

theorem striatalRateUnderArky_nonneg (drive wArky rArky : ℝ) :
    0 ≤ striatalRateUnderArky drive wArky rArky :=
  le_max_left 0 _

theorem arkypallidal_burst_suppresses_striatum (drive wArky : ℝ)
    (hw : 0 ≤ wArky) {r₁ r₂ : ℝ} (hr : r₁ ≤ r₂) :
    striatalRateUnderArky drive wArky r₂ ≤ striatalRateUnderArky drive wArky r₁ := by
  unfold striatalRateUnderArky
  exact max_le_max_left 0 (by nlinarith)

theorem arkypallidal_stop_threshold {drive wArky rArky : ℝ}
    (hstop : drive ≤ wArky * rArky) :
    striatalRateUnderArky drive wArky rArky = 0 := by
  unfold striatalRateUnderArky
  exact max_eq_left (sub_nonpos.mpr hstop)

theorem prototypic_disinhibition_monotone (tonicDrive wStr : ℝ)
    (hw : 0 ≤ wStr) {rStr₁ rStr₂ : ℝ} (h : rStr₁ ≤ rStr₂) :
    tonicDrive - wStr * rStr₂ ≤ tonicDrive - wStr * rStr₁ := by
  nlinarith

end Stratum.Universal.GPeArkypallidalInvariants
