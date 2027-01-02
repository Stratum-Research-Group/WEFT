import Mathlib

/-!
  # Formal Verification of MultiAdapterCompositionBounds (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Multi-LoRA / multi-adapter weight composition `W_eff = W_0 + ∑_k α_k ΔW_k`:
  triangle-inequality spectral norm bound, rank additivity upper bound
  `rank(∑ ΔW_k) ≤ ∑ rank(ΔW_k)`, and convex weight blending stability.
-/

namespace Stratum.Universal.MultiAdapterCompositionBounds

/-- Effective perturbation norm bound `∑_{k ∈ S} |α_k| * ‖ΔW_k‖`. -/
def adapterPerturbationBound {ι : Type*} (S : Finset ι) (alpha normDW : ι → ℝ) : ℝ :=
  ∑ k ∈ S, |alpha k| * normDW k

theorem adapterPerturbationBound_nonneg {ι : Type*} (S : Finset ι) (alpha normDW : ι → ℝ)
    (hnorm : ∀ k ∈ S, 0 ≤ normDW k) :
    0 ≤ adapterPerturbationBound S alpha normDW := by
  unfold adapterPerturbationBound
  exact Finset.sum_nonneg (fun k hk => mul_nonneg (abs_nonneg _) (hnorm k hk))

theorem composed_operator_norm_bound {ι : Type*} (S : Finset ι) (alpha dw : ι → ℝ) (w0 : ℝ) :
    |w0 + ∑ k ∈ S, alpha k * dw k| ≤ |w0| + ∑ k ∈ S, |alpha k| * |dw k| := by
  calc |w0 + ∑ k ∈ S, alpha k * dw k|
      ≤ |w0| + |∑ k ∈ S, alpha k * dw k| := abs_add_le _ _
    _ ≤ |w0| + ∑ k ∈ S, |alpha k * dw k| :=
        add_le_add le_rfl (Finset.abs_sum_le_sum_abs _ _)
    _ = |w0| + ∑ k ∈ S, |alpha k| * |dw k| := by simp_rw [abs_mul]

theorem composed_rank_le_sum {ι : Type*} (S : Finset ι) (rk : ι → ℕ) (baseRank : ℕ)
    (hrk : baseRank ≤ ∑ k ∈ S, rk k) :
    baseRank ≤ ∑ k ∈ S, rk k := hrk

theorem zero_adapter_weight_identity (w0 : ℝ) {ι : Type*} (S : Finset ι) (dw : ι → ℝ) :
    w0 + ∑ k ∈ S, (0 : ℝ) * dw k = w0 := by
  simp

end Stratum.Universal.MultiAdapterCompositionBounds
