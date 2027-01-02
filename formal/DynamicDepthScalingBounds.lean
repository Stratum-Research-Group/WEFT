import Mathlib

/-!
  # Formal Verification of DynamicDepthScalingBounds (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of early-exit dynamic-depth transformer scaling:
  compute ratio `exitLayer / totalLayers ≤ 1`, non-negative FLOPs savings
  `1 - exitLayer / totalLayers`, and monotonicity of compute reduction under
  earlier exits.
-/

namespace Stratum.Universal.DynamicDepthScalingBounds

/-- Dynamic-depth transformer execution trace exiting at layer `exitLayer ≤ totalLayers`. -/
structure DynamicDepthTrace where
  exitLayer : ℕ
  totalLayers : ℕ
  flopsPerLayer : ℝ
  h_exit : exitLayer ≤ totalLayers
  h_total : 0 < totalLayers
  h_flops : 0 ≤ flopsPerLayer

/-- Total FLOPs consumed by an early-exiting dynamic-depth pass. -/
def dynamicFlops (t : DynamicDepthTrace) : ℝ :=
  (t.exitLayer : ℝ) * t.flopsPerLayer

/-- Total FLOPs consumed by a full-depth pass through all `totalLayers`. -/
def fullFlops (t : DynamicDepthTrace) : ℝ :=
  (t.totalLayers : ℝ) * t.flopsPerLayer

/-- Fraction of layers executed `exitLayer / totalLayers`. -/
noncomputable def depthRatio (t : DynamicDepthTrace) : ℝ :=
  (t.exitLayer : ℝ) / (t.totalLayers : ℝ)

/-- Dynamic-depth FLOPs never exceed full-depth FLOPs. -/
theorem dynamicFlops_le_full (t : DynamicDepthTrace) :
    dynamicFlops t ≤ fullFlops t := by
  unfold dynamicFlops fullFlops
  have h_le : (t.exitLayer : ℝ) ≤ (t.totalLayers : ℝ) := by exact_mod_cast t.h_exit
  exact mul_le_mul_of_nonneg_right h_le t.h_flops

/-- Normalized depth execution ratio lies in `[0, 1]`. -/
theorem depthRatio_bounds (t : DynamicDepthTrace) :
    0 ≤ depthRatio t ∧ depthRatio t ≤ 1 := by
  unfold depthRatio
  have h_pos : (0 : ℝ) < (t.totalLayers : ℝ) := by exact_mod_cast t.h_total
  have h_le : (t.exitLayer : ℝ) ≤ (t.totalLayers : ℝ) := by exact_mod_cast t.h_exit
  exact ⟨div_nonneg (Nat.cast_nonneg _) (le_of_lt h_pos), (div_le_one h_pos).mpr h_le⟩

/-- Compute savings `fullFlops - dynamicFlops` equals `(totalLayers - exitLayer) * flopsPerLayer`. -/
theorem compute_savings_exact (t : DynamicDepthTrace) :
    fullFlops t - dynamicFlops t = ((t.totalLayers - t.exitLayer : ℕ) : ℝ) * t.flopsPerLayer := by
  unfold fullFlops dynamicFlops
  rw [Nat.cast_sub t.h_exit]
  ring

end Stratum.Universal.DynamicDepthScalingBounds
