import Mathlib

/-!
  # Formal Verification of StriatalCholinergicDystoniaInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Striatal cholinergic interneuron (ChI) M1/M4 muscarinic imbalance in dystonia:
  excess ACh-driven D2-MSN excitability loss vs. anticholinergic (trihexyphenidyl)
  M1 blockade restoration of striatal burst-pause gating.
-/

namespace Stratum.Universal.StriatalCholinergicDystoniaInvariants

/-- Effective muscarinic M1 drive `(1 - m1Block) * achLevel * m1Sens`. -/
def effectiveM1Drive (m1Block achLevel m1Sens : ℝ) : ℝ :=
  (1 - m1Block) * achLevel * m1Sens

theorem effectiveM1Drive_nonneg {m1Block achLevel m1Sens : ℝ}
    (hb : m1Block ≤ 1) (ha : 0 ≤ achLevel) (hs : 0 ≤ m1Sens) :
    0 ≤ effectiveM1Drive m1Block achLevel m1Sens := by
  unfold effectiveM1Drive
  exact mul_nonneg (mul_nonneg (sub_nonneg.mpr hb) ha) hs

theorem anticholinergic_reduces_hyperexcitability {m1Block achLevel m1Sens : ℝ}
    (hb0 : 0 ≤ m1Block) (hb1 : m1Block ≤ 1) (ha : 0 ≤ achLevel) (hs : 0 ≤ m1Sens) :
    effectiveM1Drive m1Block achLevel m1Sens ≤ effectiveM1Drive 0 achLevel m1Sens := by
  unfold effectiveM1Drive
  have h1 : (1 - m1Block) * achLevel ≤ (1 - 0) * achLevel := by nlinarith
  exact mul_le_mul_of_nonneg_right h1 hs

theorem ach_dopamine_opposition {dopa ach wD wA : ℝ}
    (hwD : 0 ≤ wD) (hwA : 0 ≤ wA) {a1 a2 : ℝ} (ha : a1 ≤ a2) :
    wD * dopa - wA * a2 ≤ wD * dopa - wA * a1 := by
  nlinarith

theorem full_m1_block_silences_drive (achLevel m1Sens : ℝ) :
    effectiveM1Drive 1 achLevel m1Sens = 0 := by
  unfold effectiveM1Drive
  ring

end Stratum.Universal.StriatalCholinergicDystoniaInvariants
