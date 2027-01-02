import Mathlib

/-!
  # Formal Verification of DentateGyrusOrthogonalizationInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Hippocampal dentate gyrus (DG) pattern separation: winner-take-all
  feedback inhibition, sparsity ratio bounds, and overlap orthogonalization.
-/

namespace Stratum.Universal.DentateGyrusOrthogonalizationInvariants

/-- Granule cell k-WTA thresholded activation `max 0 (input - feedbackInhib)`. -/
def dgSparseCode (input feedbackInhib : ℝ) : ℝ :=
  max 0 (input - feedbackInhib)

/-- Pattern overlap `∑_{i ∈ S} x_i * y_i` between two DG representations. -/
def patternDot {ι : Type*} (S : Finset ι) (x y : ι → ℝ) : ℝ :=
  ∑ i ∈ S, x i * y i

theorem dgSparseCode_nonneg (input feedbackInhib : ℝ) :
    0 ≤ dgSparseCode input feedbackInhib :=
  le_max_left 0 _

theorem inhibition_enforces_sparsity (input : ℝ) {inh₁ inh₂ : ℝ} (h : inh₁ ≤ inh₂) :
    dgSparseCode input inh₂ ≤ dgSparseCode input inh₁ := by
  unfold dgSparseCode
  exact max_le_max_left 0 (by linarith)

theorem patternDot_nonneg_of_relu {ι : Type*} (S : Finset ι) (x y : ι → ℝ)
    (hx : ∀ i ∈ S, 0 ≤ x i) (hy : ∀ i ∈ S, 0 ≤ y i) :
    0 ≤ patternDot S x y := by
  unfold patternDot
  exact Finset.sum_nonneg (fun i hi => mul_nonneg (hx i hi) (hy i hi))

theorem pattern_separation_reduces_overlap {ι : Type*} (S : Finset ι)
    (x₁ y₁ x₂ y₂ : ι → ℝ)
    (h1 : ∀ i ∈ S, 0 ≤ x₂ i * y₂ i)
    (h2 : ∀ i ∈ S, x₂ i * y₂ i ≤ x₁ i * y₁ i) :
    patternDot S x₂ y₂ ≤ patternDot S x₁ y₁ := by
  unfold patternDot
  exact Finset.sum_le_sum h2

end Stratum.Universal.DentateGyrusOrthogonalizationInvariants
