import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-!
# Vagal Anti-Inflammatory Invariants

Formalizes cholinergic anti-inflammatory reflex invariants: efferent vagal
tone suppresses macrophage pro-inflammatory cytokine release (TNF-α) while
preserving non-negative baseline homeostasis.
-/

namespace VagalAntiInflammatoryInvariants

structure CholinergicReflex where
  baselineCytokine : ℝ
  vagalTone : ℝ
  suppressionCoeff : ℝ
  netCytokine : ℝ
  h_base_nonneg : 0 ≤ baselineCytokine
  h_vagal_nonneg : 0 ≤ vagalTone
  h_coeff_nonneg : 0 ≤ suppressionCoeff
  h_net_def : netCytokine = baselineCytokine - suppressionCoeff * vagalTone

/-- Vagal cholinergic activation cannot increase net cytokine levels above baseline. -/
theorem vagal_tone_reduces_cytokine (R : CholinergicReflex) :
    R.netCytokine ≤ R.baselineCytokine := by
  have h_supp : 0 ≤ R.suppressionCoeff * R.vagalTone :=
    mul_nonneg R.h_coeff_nonneg R.h_vagal_nonneg
  linarith [R.h_net_def]

end VagalAntiInflammatoryInvariants
