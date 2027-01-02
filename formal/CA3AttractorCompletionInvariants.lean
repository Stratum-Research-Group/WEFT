import Mathlib

/-!
  # Formal Verification of CA3AttractorCompletionInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Hippocampal CA3 recurrent autoassociative Hopfield network:
  Hamming overlap, symmetric energy descent, and pattern completion bounds.
-/

namespace Stratum.Universal.CA3AttractorCompletionInvariants

/-- Hopfield / CA3 recurrent overlap `m(ξ, σ) = (1 / N) * ∑_{i} ξ_i * σ_i`. -/
noncomputable def patternOverlap {ι : Type*} (S : Finset ι) (xi sigma : ι → ℝ) : ℝ :=
  (∑ i ∈ S, xi i * sigma i) / (S.card : ℝ)

/-- Symmetric quadratic energy `E(σ) = -1/2 * ∑_{i,j} W_{ij} σ_i σ_j`. -/
noncomputable def recurrentEnergy {ι : Type*} (S : Finset ι) (W : ι → ι → ℝ) (sigma : ι → ℝ) : ℝ :=
  -(1 / 2) * ∑ i ∈ S, ∑ j ∈ S, W i j * sigma i * sigma j

theorem patternOverlap_self_bipolar {ι : Type*} (S : Finset ι) (hS : S.Nonempty)
    (xi : ι → ℝ) (hbip : ∀ i ∈ S, xi i = 1 ∨ xi i = -1) :
    patternOverlap S xi xi = 1 := by
  unfold patternOverlap
  have hsum : ∑ i ∈ S, xi i * xi i = (S.card : ℝ) := by
    calc ∑ i ∈ S, xi i * xi i
        = ∑ _i ∈ S, (1 : ℝ) := by
          apply Finset.sum_congr rfl
          intro i hi
          rcases hbip i hi with h | h <;> simp [h]
      _ = (S.card : ℝ) := by simp
  rw [hsum]
  have hcard : (S.card : ℝ) ≠ 0 := by exact_mod_cast Finset.Nonempty.card_ne_zero hS
  exact div_self hcard

theorem patternOverlap_abs_le_one {ι : Type*} (S : Finset ι) (hS : S.Nonempty)
    (xi sigma : ι → ℝ)
    (hxi : ∀ i ∈ S, |xi i| ≤ 1) (hsigma : ∀ i ∈ S, |sigma i| ≤ 1) :
    |patternOverlap S xi sigma| ≤ 1 := by
  unfold patternOverlap
  have hcard_pos : (0 : ℝ) < S.card := by exact_mod_cast Finset.Nonempty.card_pos hS
  rw [abs_div, abs_of_pos hcard_pos, div_le_one hcard_pos]
  calc |∑ i ∈ S, xi i * sigma i|
      ≤ ∑ i ∈ S, |xi i * sigma i| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ i ∈ S, |xi i| * |sigma i| := by simp_rw [abs_mul]
    _ ≤ ∑ _i ∈ S, (1 : ℝ) := by
        apply Finset.sum_le_sum
        intro i hi
        exact mul_le_one₀ (hxi i hi) (abs_nonneg _) (hsigma i hi)
    _ = (S.card : ℝ) := by simp

theorem asynchronous_flip_energy_drop {h σ_old σ_new : ℝ}
    (hsign : 0 ≤ h * (σ_new - σ_old)) :
    -h * σ_new ≤ -h * σ_old := by
  linarith

theorem attractor_norm_sq_nonneg {ι : Type*} (S : Finset ι) (sigma : ι → ℝ) :
    0 ≤ ∑ i ∈ S, sigma i ^ 2 :=
  Finset.sum_nonneg (fun _ _ => sq_nonneg _)

end Stratum.Universal.CA3AttractorCompletionInvariants
