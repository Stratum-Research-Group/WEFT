import Mathlib

/-!
  # Formal Verification of SpinalPresynapticPADInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Spinal primary afferent depolarization (PAD) & GABA_A presynaptic inhibition:
  shunting conductance reduces EPSP amplitude `V_epsp = I_syn / (g_leak + g_PAD)`,
  monotone attenuation with `g_PAD ≥ 0`, and selective sensory gating.
-/

namespace Stratum.Universal.SpinalPresynapticPADInvariants

/-- Shunted afferent terminal depolarization `I_syn / (g_leak + g_PAD)`. -/
noncomputable def shuntedAfferentEPSP (iSyn gLeak gPAD : ℝ) : ℝ :=
  iSyn / (gLeak + gPAD)

theorem pad_attenuates_epsp {iSyn gLeak gPAD : ℝ}
    (hi : 0 ≤ iSyn) (hl : 0 < gLeak) (hp : 0 ≤ gPAD) :
    shuntedAfferentEPSP iSyn gLeak gPAD ≤ shuntedAfferentEPSP iSyn gLeak 0 := by
  unfold shuntedAfferentEPSP
  rw [add_zero]
  exact div_le_div_of_nonneg_left hi hl (by linarith)

theorem shuntedAfferentEPSP_nonneg {iSyn gLeak gPAD : ℝ}
    (hi : 0 ≤ iSyn) (hl : 0 < gLeak) (hp : 0 ≤ gPAD) :
    0 ≤ shuntedAfferentEPSP iSyn gLeak gPAD :=
  div_nonneg hi (by linarith)

theorem pad_conductance_monotone {iSyn gLeak g1 g2 : ℝ}
    (hi : 0 ≤ iSyn) (hl : 0 < gLeak) (hg1 : 0 ≤ g1) (hle : g1 ≤ g2) :
    shuntedAfferentEPSP iSyn gLeak g2 ≤ shuntedAfferentEPSP iSyn gLeak g1 := by
  unfold shuntedAfferentEPSP
  exact div_le_div_of_nonneg_left hi (by linarith) (by linarith)

theorem gaba_a_chloride_shunt_factor_le_one {gLeak gPAD : ℝ}
    (hl : 0 < gLeak) (hp : 0 ≤ gPAD) :
    gLeak / (gLeak + gPAD) ≤ 1 := by
  rw [div_le_one (by linarith)]
  linarith

end Stratum.Universal.SpinalPresynapticPADInvariants
