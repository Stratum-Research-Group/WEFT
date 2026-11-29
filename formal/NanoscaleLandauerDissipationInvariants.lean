-- WEFT:PROTECTED (hand-written; auto_upgrade must not overwrite)
import Mathlib

/-!
# Finite-time Landauer erasure (Target #548)

`W(τ) = kT ln 2 + C/τ` with `C ≥ 0`, `τ > 0`.  Proven: `W ≥ kT ln 2`,
`W` is antitone in τ, and `W → kT ln 2` (dissipation ≤ ε once τ ≥ C/ε).
-/

namespace Weft.Landauer

noncomputable def work (kT C τ : ℝ) : ℝ := kT * Real.log 2 + C / τ

theorem work_ge_landauer (kT C τ : ℝ) (hC : 0 ≤ C) (hτ : 0 < τ) :
    kT * Real.log 2 ≤ work kT C τ := by
  unfold work
  have : 0 ≤ C / τ := div_nonneg hC hτ.le
  linarith

theorem work_antitone (kT C : ℝ) (hC : 0 ≤ C) {τ₁ τ₂ : ℝ}
    (h1 : 0 < τ₁) (h12 : τ₁ ≤ τ₂) : work kT C τ₂ ≤ work kT C τ₁ := by
  unfold work
  have : C / τ₂ ≤ C / τ₁ := div_le_div_of_nonneg_left hC h1 h12
  linarith

theorem dissipation_small (C ε τ : ℝ) (hε : 0 < ε) (hτ : C / ε ≤ τ)
    (hτpos : 0 < τ) : C / τ ≤ ε := by
  rw [div_le_iff₀ hτpos]
  have := (div_le_iff₀ hε).mp hτ
  linarith

end Weft.Landauer
