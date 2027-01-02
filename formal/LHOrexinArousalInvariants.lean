import Mathlib

/-!
  # Formal Verification of LHOrexinArousalInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Lateral hypothalamic (LH) orexin/hypocretin arousal-stabilization flip-flop:
  wake-promoting orexinergic drive vs. VLPO sleep-promoting GABAergic drive,
  arousal stability margin, and orexin-loss narcolepsy transition bounds.
-/

namespace Stratum.Universal.LHOrexinArousalInvariants

/-- Flip-flop sleep-wake arousal state with orexin stabilization drive. -/
structure ArousalFlipFlop where
  monoaminergicWake : ℝ
  orexinDrive : ℝ
  vlpoSleep : ℝ
  orexin_nonneg : 0 ≤ orexinDrive

/-- Net wakefulness margin `W - S + Orexin`. -/
def wakeMargin (ff : ArousalFlipFlop) : ℝ :=
  ff.monoaminergicWake + ff.orexinDrive - ff.vlpoSleep

theorem orexin_stabilizes_wakefulness (wake vlpo : ℝ) {ox₁ ox₂ : ℝ}
    (h1 : 0 ≤ ox₁) (h2 : 0 ≤ ox₂) (hle : ox₁ ≤ ox₂) :
    wakeMargin ⟨wake, ox₁, vlpo, h1⟩ ≤ wakeMargin ⟨wake, ox₂, vlpo, h2⟩ := by
  unfold wakeMargin
  dsimp only
  linarith

theorem wakeMargin_above_zero_sustains_wake (ff : ArousalFlipFlop)
    (h : ff.vlpoSleep < ff.monoaminergicWake + ff.orexinDrive) :
    0 < wakeMargin ff := by
  unfold wakeMargin
  linarith

theorem orexin_depletion_narrows_margin (ff : ArousalFlipFlop) :
    wakeMargin ⟨ff.monoaminergicWake, 0, ff.vlpoSleep, le_rfl⟩ ≤ wakeMargin ff := by
  unfold wakeMargin
  dsimp only
  linarith [ff.orexin_nonneg]

theorem vlpo_inhibition_opposes_wake (wake ox : ℝ) (hox : 0 ≤ ox) {s₁ s₂ : ℝ} (hs : s₁ ≤ s₂) :
    wakeMargin ⟨wake, ox, s₂, hox⟩ ≤ wakeMargin ⟨wake, ox, s₁, hox⟩ := by
  unfold wakeMargin
  dsimp only
  linarith

end Stratum.Universal.LHOrexinArousalInvariants
