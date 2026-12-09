import Mathlib

/-!
  # Formal Verification of CrossedExtensorReflexInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Spinal crossed-extensor reflex: reciprocal inhibition between ipsilateral
  flexor/extensor and contralateral extensor/flexor motor pools.
-/

namespace Stratum.Universal.CrossedExtensorReflexInvariants

/-- Bilateral spinal motor pool state driven by ipsilateral nociceptive input `N ≥ 0`. -/
structure BilateralReflexPool where
  nociceptiveDrive : ℝ
  ipsiFlexorGain : ℝ
  contraExtensorGain : ℝ
  reciprocalInhib : ℝ
  noci_nonneg : 0 ≤ nociceptiveDrive
  ipsi_pos : 0 < ipsiFlexorGain
  contra_pos : 0 < contraExtensorGain
  inhib_nonneg : 0 ≤ reciprocalInhib

/-- Ipsilateral flexor excitation minus reciprocal inhibition. -/
def ipsiFlexorNet (p : BilateralReflexPool) : ℝ :=
  p.ipsiFlexorGain * p.nociceptiveDrive

/-- Ipsilateral extensor suppression `-reciprocalInhib * nociceptiveDrive`. -/
def ipsiExtensorNet (p : BilateralReflexPool) : ℝ :=
  -p.reciprocalInhib * p.nociceptiveDrive

/-- Contralateral extensor excitation supporting postural load transfer. -/
def contraExtensorNet (p : BilateralReflexPool) : ℝ :=
  p.contraExtensorGain * p.nociceptiveDrive

theorem ipsiFlexor_nonneg (p : BilateralReflexPool) :
    0 ≤ ipsiFlexorNet p := by
  unfold ipsiFlexorNet
  exact mul_nonneg (le_of_lt p.ipsi_pos) p.noci_nonneg

theorem ipsiExtensor_suppressed (p : BilateralReflexPool) :
    ipsiExtensorNet p ≤ 0 := by
  unfold ipsiExtensorNet
  nlinarith [p.inhib_nonneg, p.noci_nonneg]

theorem contraExtensor_nonneg (p : BilateralReflexPool) :
    0 ≤ contraExtensorNet p := by
  unfold contraExtensorNet
  exact mul_nonneg (le_of_lt p.contra_pos) p.noci_nonneg

theorem reciprocal_opposition (p : BilateralReflexPool) :
    ipsiExtensorNet p ≤ ipsiFlexorNet p := by
  exact le_trans (ipsiExtensor_suppressed p) (ipsiFlexor_nonneg p)

end Stratum.Universal.CrossedExtensorReflexInvariants
