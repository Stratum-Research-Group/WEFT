import Mathlib

/-!
  # Formal Verification of ParoxysmalDyskinesiaInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Paroxysmal kinesigenic/non-kinesigenic dyskinesia (PKD/PNKD) striatal
  excitability model: PRRT2 / KCNMA1 synaptic hyperexcitability gain,
  depolarization threshold margin, and carbamazepine Na⁺-channel stabilization.
-/

namespace Stratum.Universal.ParoxysmalDyskinesiaInvariants

/-- Striatal burst threshold margin `V_thresh - (V_rest + g_exc * input)`. -/
def burstThresholdMargin (vThresh vRest gExc input : ℝ) : ℝ :=
  vThresh - (vRest + gExc * input)

/-- Sodium-channel blocker attenuation `g_eff = (1 - β_drug) * g_exc` for `β_drug ∈ [0, 1]`. -/
def attenuatedExcitability (betaDrug gExc : ℝ) : ℝ :=
  (1 - betaDrug) * gExc

theorem drug_attenuation_increases_margin {vThresh vRest gExc input beta : ℝ}
    (hb0 : 0 ≤ beta) (hb1 : beta ≤ 1) (hg : 0 ≤ gExc) (hi : 0 ≤ input) :
    burstThresholdMargin vThresh vRest gExc input ≤
      burstThresholdMargin vThresh vRest (attenuatedExcitability beta gExc) input := by
  unfold burstThresholdMargin attenuatedExcitability
  have h1 : (1 - beta) * gExc ≤ gExc := by nlinarith
  have h2 : (1 - beta) * gExc * input ≤ gExc * input := mul_le_mul_of_nonneg_right h1 hi
  linarith

theorem subthreshold_input_no_paroxysm {vThresh vRest gExc input : ℝ}
    (h : vRest + gExc * input < vThresh) :
    0 < burstThresholdMargin vThresh vRest gExc input := by
  unfold burstThresholdMargin
  linarith

theorem attenuatedExcitability_nonneg {beta gExc : ℝ} (hb1 : beta ≤ 1) (hg : 0 ≤ gExc) :
    0 ≤ attenuatedExcitability beta gExc := by
  unfold attenuatedExcitability
  exact mul_nonneg (sub_nonneg.mpr hb1) hg

theorem kinesigenic_trigger_monotone (vThresh vRest gExc : ℝ) (hg : 0 ≤ gExc)
    {i₁ i₂ : ℝ} (hi : i₁ ≤ i₂) :
    burstThresholdMargin vThresh vRest gExc i₂ ≤
      burstThresholdMargin vThresh vRest gExc i₁ := by
  unfold burstThresholdMargin
  nlinarith

end Stratum.Universal.ParoxysmalDyskinesiaInvariants
