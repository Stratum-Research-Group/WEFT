import Mathlib

/-!
  # Formal Verification of MeningealLymphaticsInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Meningeal lymphatic (dural) drainage & CSF-to-deep-cervical-lymph-node
  clearance: Starling-lymphatic outflow balance, VEGF-C lymphangiogenesis
  conductance scaling, and exponential macromolecular washout.
-/

namespace Stratum.Universal.MeningealLymphaticsInvariants

/-- Meningeal lymphatic outflow `Q_lymph = L_lymph * max 0 (P_csf - P_node)`. -/
def lymphaticOutflow (conductance pCSF pNode : ℝ) : ℝ :=
  conductance * max 0 (pCSF - pNode)

theorem lymphaticOutflow_nonneg {conductance : ℝ} (hc : 0 ≤ conductance) (pCSF pNode : ℝ) :
    0 ≤ lymphaticOutflow conductance pCSF pNode := by
  unfold lymphaticOutflow
  exact mul_nonneg hc (le_max_left 0 _)

theorem vegfc_increases_drainage {c₁ c₂ pCSF pNode : ℝ} (hle : c₁ ≤ c₂) :
    lymphaticOutflow c₁ pCSF pNode ≤ lymphaticOutflow c₂ pCSF pNode := by
  unfold lymphaticOutflow
  exact mul_le_mul_of_nonneg_right hle (le_max_left 0 _)

theorem backpressure_stops_drainage (conductance pCSF pNode : ℝ) (h : pCSF ≤ pNode) :
    lymphaticOutflow conductance pCSF pNode = 0 := by
  unfold lymphaticOutflow
  rw [max_eq_left (sub_nonpos.mpr h), mul_zero]

theorem dural_tracer_washout_monotone {c0 k t₁ t₂ : ℝ}
    (hc : 0 ≤ c0) (hk : 0 ≤ k) (ht : t₁ ≤ t₂) :
    c0 * Real.exp (-k * t₂) ≤ c0 * Real.exp (-k * t₁) := by
  apply mul_le_mul_of_nonneg_left _ hc
  apply Real.exp_le_exp.mpr
  nlinarith

end Stratum.Universal.MeningealLymphaticsInvariants
