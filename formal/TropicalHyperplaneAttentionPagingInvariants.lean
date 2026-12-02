import Mathlib

/-!
  # Formal Verification of TropicalHyperplaneAttentionPagingInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of tropical-hyperplane attention paging:
  tropical projective shift invariance `f(x + c·1) = f(x) + c`, hyperplane
  locus invariance under additive translations, boundary evaluation equality,
  and coordinate monotonicity.
-/

namespace Stratum.Universal.TropicalHyperplaneAttentionPagingInvariants

/-- Two-term tropical linear form `max (a₀ + x₀) (a₁ + x₁)`. -/
def tropPairEval (a₀ a₁ x₀ x₁ : ℝ) : ℝ :=
  max (a₀ + x₀) (a₁ + x₁)

/-- Tropical hyperplane decision boundary where both terms attain the maximum. -/
def onTropicalHyperplane2 (a₀ a₁ x₀ x₁ : ℝ) : Prop :=
  a₀ + x₀ = a₁ + x₁

/-- Tropical projective shift invariance: shifting all coordinates by `c` shifts output by `c`. -/
theorem tropPairEval_shift_invariant (a₀ a₁ x₀ x₁ c : ℝ) :
    tropPairEval a₀ a₁ (x₀ + c) (x₁ + c) = tropPairEval a₀ a₁ x₀ x₁ + c := by
  unfold tropPairEval
  have h1 : a₀ + (x₀ + c) = (a₀ + x₀) + c := by ring
  have h2 : a₁ + (x₁ + c) = (a₁ + x₁) + c := by ring
  rw [h1, h2, max_add]

/-- The tropical hyperplane decision boundary is invariant under uniform shifts `x ↦ x + c`. -/
theorem onTropicalHyperplane2_shift_invariant (a₀ a₁ x₀ x₁ c : ℝ) :
    onTropicalHyperplane2 a₀ a₁ (x₀ + c) (x₁ + c) ↔ onTropicalHyperplane2 a₀ a₁ x₀ x₁ := by
  unfold onTropicalHyperplane2
  constructor <;> intro h <;> linarith

/-- Along the tropical hyperplane boundary, `tropPairEval` equals `a₀ + x₀`. -/
theorem onTropicalHyperplane2_eval_eq (a₀ a₁ x₀ x₁ : ℝ)
    (h_on : onTropicalHyperplane2 a₀ a₁ x₀ x₁) :
    tropPairEval a₀ a₁ x₀ x₁ = a₀ + x₀ := by
  unfold tropPairEval
  unfold onTropicalHyperplane2 at h_on
  rw [← h_on, max_self]

/-- Tropical linear evaluation is monotonically non-decreasing in both coordinates. -/
theorem tropPairEval_monotone (a₀ a₁ : ℝ) {x₀ y₀ x₁ y₁ : ℝ}
    (hx : x₀ ≤ y₀) (hy : x₁ ≤ y₁) :
    tropPairEval a₀ a₁ x₀ x₁ ≤ tropPairEval a₀ a₁ y₀ y₁ := by
  unfold tropPairEval
  exact max_le_max (add_le_add_right hx a₀) (add_le_add_right hy a₁)

end Stratum.Universal.TropicalHyperplaneAttentionPagingInvariants
