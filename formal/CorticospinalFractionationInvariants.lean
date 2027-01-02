import Mathlib

/-!
  # Formal Verification of CorticospinalFractionationInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Corticospinal tract digit fractionation: muscle synergy sparsity,
  individuation index `I_ind = 1 - ∑_{j ≠ k} |a_j| / ∑_j |a_j|`,
  and antagonist co-contraction inhibition bounds.
-/

namespace Stratum.Universal.CorticospinalFractionationInvariants

/-- Digit individuation index `1 - offTarget / total` when `total > 0`. -/
noncomputable def individuationIndex (targetForce offTargetForce : ℝ) : ℝ :=
  targetForce / (targetForce + offTargetForce)

/-- Selective corticospinal activation after surround inhibition `max 0 (drive - inhib)`. -/
def fractionatedDrive (drive surroundInhib : ℝ) : ℝ :=
  max 0 (drive - surroundInhib)

theorem individuationIndex_nonneg {t o : ℝ} (ht : 0 ≤ t) (ho : 0 ≤ o) :
    0 ≤ individuationIndex t o := by
  unfold individuationIndex
  exact div_nonneg ht (add_nonneg ht ho)

theorem individuationIndex_le_one {t o : ℝ} (ht : 0 < t) (ho : 0 ≤ o) :
    individuationIndex t o ≤ 1 := by
  unfold individuationIndex
  rw [div_le_one (by linarith)]
  linarith

theorem perfect_fractionation_zero_spillover {t : ℝ} (ht : 0 < t) :
    individuationIndex t 0 = 1 := by
  unfold individuationIndex
  rw [add_zero, div_self (ne_of_gt ht)]

theorem surround_inhibition_reduces_spillover (drive : ℝ) {i₁ i₂ : ℝ} (h : i₁ ≤ i₂) :
    fractionatedDrive drive i₂ ≤ fractionatedDrive drive i₁ := by
  unfold fractionatedDrive
  exact max_le_max_left 0 (by linarith)

end Stratum.Universal.CorticospinalFractionationInvariants
