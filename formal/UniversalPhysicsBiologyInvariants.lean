import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# Universal Physics Biology Invariants

Formalizes universal cross-domain invariants linking physical dissipation bounds
with biological metabolic free-energy budgets.
-/

namespace UniversalPhysicsBiologyInvariants

structure BioPhysicalBudget where
  atpSupply : ℝ
  entropyExport : ℝ
  heatDissipation : ℝ
  temperature : ℝ
  h_temp_pos : 0 < temperature
  h_second_law : heatDissipation ≤ temperature * entropyExport
  h_metabolic : 0 ≤ atpSupply

/-- Non-negative entropy export is required whenever heat dissipation is non-negative. -/
theorem entropy_export_nonneg_of_heat (B : BioPhysicalBudget) (h_heat : 0 ≤ B.heatDissipation) :
    0 ≤ B.entropyExport := by
  have h1 : 0 ≤ B.temperature * B.entropyExport := le_trans h_heat B.h_second_law
  exact nonneg_of_mul_nonneg_right h1 B.h_temp_pos

/-- Total usable bio-physical work plus dissipation remains bounded below by zero. -/
theorem metabolic_budget_nonneg (B : BioPhysicalBudget) (h_heat : 0 ≤ B.heatDissipation) :
    0 ≤ B.atpSupply + B.heatDissipation := by
  linarith [B.h_metabolic]

end UniversalPhysicsBiologyInvariants
