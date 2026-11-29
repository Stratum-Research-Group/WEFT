-- WEFT:PROTECTED (hand-written; auto_upgrade must not overwrite)
import Mathlib

/-! Gao–Jafferis–Wall traversable wormhole shift ΔV = -g exp(2π ts / β) and fidelity bounds. -/
namespace Weft.Wormhole

noncomputable def horizonShift (g β ts : ℝ) : ℝ := -g * Real.exp (2 * Real.pi * ts / β)
noncomputable def fidelity (g κ : ℝ) : ℝ := 1 / (1 + κ / g ^ 2)

theorem double_trace_opens_throat (g β ts : ℝ) (hg : 0 < g) :
    horizonShift g β ts < 0 := by
  unfold horizonShift
  have hexp : 0 < Real.exp (2 * Real.pi * ts / β) := Real.exp_pos _
  nlinarith

theorem classical_anec_blocks_throat (g β ts : ℝ) (hg : g ≤ 0) :
    0 ≤ horizonShift g β ts := by
  unfold horizonShift
  have hexp : 0 < Real.exp (2 * Real.pi * ts / β) := Real.exp_pos _
  nlinarith

theorem fidelity_in_unit_interval (g κ : ℝ) (hg : g ≠ 0) (hκ : 0 < κ) :
    0 < fidelity g κ ∧ fidelity g κ < 1 := by
  unfold fidelity
  have hg2 : 0 < g ^ 2 := sq_pos_of_ne_zero hg
  have hq : 0 < κ / g ^ 2 := div_pos hκ hg2
  refine ⟨by positivity, ?_⟩
  rw [div_lt_one (by linarith)]
  linarith

end Weft.Wormhole
