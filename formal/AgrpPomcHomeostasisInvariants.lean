import Mathlib

/-!
  # Formal Verification of AgrpPomcHomeostasisInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of hypothalamic AgRP/POMC feeding homeostasis:
  net orexigenic drive `AgRP - POMC`, equivalence of the satiety regime with
  non-positive feeding drive, positive drive in the hunger regime, and mutual
  exclusivity of satiety and hunger regimes.
-/

namespace Stratum.Universal.AgrpPomcHomeostasisInvariants

/-- Arcuate nucleus AgRP / POMC firing-rate state. -/
structure ArcuatePopulationState where
  agrpActivity : ℝ
  pomcActivity : ℝ

/-- Net orexigenic feeding drive `AgRP - POMC`. -/
def netFeedingDrive (s : ArcuatePopulationState) : ℝ :=
  s.agrpActivity - s.pomcActivity

/-- Satiety regime: POMC anorexigenic tone dominates AgRP (`AgRP ≤ POMC`). -/
def satietyRegime (s : ArcuatePopulationState) : Prop :=
  s.agrpActivity ≤ s.pomcActivity

/-- Hunger regime: AgRP orexigenic tone strictly exceeds POMC (`POMC < AgRP`). -/
def hungerRegime (s : ArcuatePopulationState) : Prop :=
  s.pomcActivity < s.agrpActivity

/-- Satiety regime holds iff net feeding drive is non-positive (`netFeedingDrive ≤ 0`). -/
theorem satiety_regime_verified (s : ArcuatePopulationState) :
    satietyRegime s ↔ netFeedingDrive s ≤ 0 := by
  unfold satietyRegime netFeedingDrive
  exact sub_nonpos.symm

/-- Hunger regime implies strictly positive orexigenic feeding drive. -/
theorem hunger_stability_verified (s : ArcuatePopulationState) (h : hungerRegime s) :
    0 < netFeedingDrive s := by
  unfold hungerRegime at h
  unfold netFeedingDrive
  exact sub_pos.mpr h

/-- Satiety and hunger regimes are mutually exclusive. -/
theorem satiety_hunger_mutually_exclusive (s : ArcuatePopulationState) :
    ¬(satietyRegime s ∧ hungerRegime s) := by
  unfold satietyRegime hungerRegime
  rintro ⟨h1, h2⟩
  linarith

end Stratum.Universal.AgrpPomcHomeostasisInvariants
