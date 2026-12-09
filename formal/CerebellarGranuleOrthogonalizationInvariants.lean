import Mathlib

/-!
  # Formal Verification of CerebellarGranuleOrthogonalizationInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Marr-Albus cerebellar granule cell expansion recoding: sparse coding
  overlap reduction, Golgi inhibition thresholding, and dimension expansion.
-/

namespace Stratum.Universal.CerebellarGranuleOrthogonalizationInvariants

/-- Sparse granule activity vector thresholded by Golgi inhibition `θ`. -/
def granuleActivation (drive theta : ℝ) : ℝ :=
  max 0 (drive - theta)

theorem granuleActivation_nonneg (drive theta : ℝ) :
    0 ≤ granuleActivation drive theta :=
  le_max_left 0 _

theorem golgi_inhibition_sparsifies (drive : ℝ) {theta₁ theta₂ : ℝ} (ht : theta₁ ≤ theta₂) :
    granuleActivation drive theta₂ ≤ granuleActivation drive theta₁ := by
  unfold granuleActivation
  exact max_le_max_left 0 (by linarith)

theorem orthogonal_patterns_zero_dot {ι : Type*} (S : Finset ι) (x y : ι → ℝ)
    (hdisj : ∀ i ∈ S, x i = 0 ∨ y i = 0) :
    ∑ i ∈ S, x i * y i = 0 := by
  apply Finset.sum_eq_zero
  intro i hi
  rcases hdisj i hi with hx | hy
  · simp [hx]
  · simp [hy]

theorem expansion_ratio_gt_one {nMossy nGranule : ℕ} (hM : 0 < nMossy) (hG : nMossy < nGranule) :
    (1 : ℝ) < (nGranule : ℝ) / (nMossy : ℝ) := by
  have hM_pos : (0 : ℝ) < nMossy := by exact_mod_cast hM
  rw [one_lt_div hM_pos]
  exact_mod_cast hG

end Stratum.Universal.CerebellarGranuleOrthogonalizationInvariants
