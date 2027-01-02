import Mathlib

/-!
  # Formal Verification of TropicalJacobianAttentionInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of tropical piecewise-linear attention Jacobians:
  1-Lipschitz stability of tropical max-pooling `|max(a₁, b₁) - max(a₂, b₂)| ≤ max(|a₁ - a₂|, |b₁ - b₂|)`,
  1-Lipschitz stability, non-negativity, and idempotence of tropical ReLU.
-/

namespace Stratum.Universal.TropicalJacobianAttentionInvariants

/-- Tropical two-way max-logit aggregator. -/
def tropLogitMax (a b : ℝ) : ℝ :=
  max a b

/-- Tropical ReLU activation `max x 0`. -/
def tropReLU (x : ℝ) : ℝ :=
  max x 0

/-- Tropical max-logit aggregation is 1-Lipschitz in `L∞`:
    `|max a₁ b₁ - max a₂ b₂| ≤ max |a₁ - a₂| |b₁ - b₂|`. -/
theorem tropLogitMax_lipschitz (a₁ b₁ a₂ b₂ : ℝ) :
    |tropLogitMax a₁ b₁ - tropLogitMax a₂ b₂| ≤ max |a₁ - a₂| |b₁ - b₂| := by
  unfold tropLogitMax
  rw [abs_sub_le_iff]
  have ha1 : a₁ - a₂ ≤ max |a₁ - a₂| |b₁ - b₂| :=
    le_trans (le_abs_self _) (le_max_left _ _)
  have hb1 : b₁ - b₂ ≤ max |a₁ - a₂| |b₁ - b₂| :=
    le_trans (le_abs_self _) (le_max_right _ _)
  have ha2 : a₂ - a₁ ≤ max |a₁ - a₂| |b₁ - b₂| := by
    rw [abs_sub_comm a₁ a₂]
    exact le_trans (le_abs_self _) (le_max_left _ _)
  have hb2 : b₂ - b₁ ≤ max |a₁ - a₂| |b₁ - b₂| := by
    rw [abs_sub_comm b₁ b₂]
    exact le_trans (le_abs_self _) (le_max_right _ _)
  constructor
  · have h_le : max a₁ b₁ ≤ max a₂ b₂ + max |a₁ - a₂| |b₁ - b₂| :=
      max_le (le_trans (by linarith) (add_le_add (le_max_left a₂ b₂) le_rfl))
             (le_trans (by linarith) (add_le_add (le_max_right a₂ b₂) le_rfl))
    linarith
  · have h_le : max a₂ b₂ ≤ max a₁ b₁ + max |a₁ - a₂| |b₁ - b₂| :=
      max_le (le_trans (by linarith) (add_le_add (le_max_left a₁ b₁) le_rfl))
             (le_trans (by linarith) (add_le_add (le_max_right a₁ b₁) le_rfl))
    linarith

/-- Tropical ReLU is 1-Lipschitz: `|ReLU(x) - ReLU(y)| ≤ |x - y|`. -/
theorem tropReLU_lipschitz (x y : ℝ) :
    |tropReLU x - tropReLU y| ≤ |x - y| := by
  unfold tropReLU
  have h := tropLogitMax_lipschitz x 0 y 0
  unfold tropLogitMax at h
  simpa using h

/-- Tropical ReLU output is always non-negative. -/
theorem tropReLU_nonneg (x : ℝ) :
    0 ≤ tropReLU x :=
  le_max_right x 0

/-- Tropical ReLU is idempotent: `ReLU(ReLU(x)) = ReLU(x)`. -/
theorem tropReLU_idempotent (x : ℝ) :
    tropReLU (tropReLU x) = tropReLU x := by
  unfold tropReLU
  exact max_eq_left (le_max_right x 0)

end Stratum.Universal.TropicalJacobianAttentionInvariants
