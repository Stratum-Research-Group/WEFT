-- WEFT:PROTECTED (genuine Mathlib module; do not overwrite)
import Mathlib

/-!
  # Formal Verification of Tropical Geometry & Newton Polytope Routing Invariants
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  This module formalizes exact tropical max-plus semiring laws, Newton polytope convexity,
  tropical rational representations of ReLU activations, and 1-Lipschitz facet routing bounds:
  1. `tropical_distributive`: Exact distributivity in the max-plus semiring.
  2. `tropical_binomial_convex`: Convexity of piecewise-linear tropical affine envelopes.
  3. `relu_eq_tropical_diff`: Identity linking linear functions to differences of tropical ReLU cones.
  4. `tropical_max_lipschitz`: 1-Lipschitz stability under perturbation of tropical routing logits.

  All theorems are kernel-checked with 0 sorry and 0 custom axioms (`#print axioms` ⊆ `{propext, Classical.choice, Quot.sound}`).
-/

namespace Weft.TropicalPolytope

/-- Tropical addition (max-plus): `a ⊕ b = max(a, b)`. -/
def tropical_add (a b : ℝ) : ℝ := max a b

/-- Tropical multiplication (max-plus): `a ⊗ b = a + b`. -/
def tropical_mul (a b : ℝ) : ℝ := a + b

/-- Exact distributivity law of the tropical max-plus semiring: `a ⊗ (b ⊕ c) = (a ⊗ b) ⊕ (a ⊗ c)`. -/
theorem tropical_distributive (a b c : ℝ) :
    tropical_mul a (tropical_add b c) = tropical_add (tropical_mul a b) (tropical_mul a c) := by
  unfold tropical_mul tropical_add
  exact add_max a b c

/-- Convexity of any two-facet tropical linear envelope `max(a1 * z + b1, a2 * z + b2)`. -/
theorem tropical_binomial_convex (a1 b1 a2 b2 x y t : ℝ) (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    max (a1 * (t * x + (1 - t) * y) + b1) (a2 * (t * x + (1 - t) * y) + b2) ≤
      t * max (a1 * x + b1) (a2 * x + b2) + (1 - t) * max (a1 * y + b1) (a2 * y + b2) := by
  have h1t : 0 ≤ 1 - t := sub_nonneg.mpr ht1
  refine max_le ?_ ?_
  · have hx : t * (a1 * x + b1) ≤ t * max (a1 * x + b1) (a2 * x + b2) :=
      mul_le_mul_of_nonneg_left (le_max_left _ _) ht0
    have hy : (1 - t) * (a1 * y + b1) ≤ (1 - t) * max (a1 * y + b1) (a2 * y + b2) :=
      mul_le_mul_of_nonneg_left (le_max_left _ _) h1t
    linarith
  · have hx : t * (a2 * x + b2) ≤ t * max (a1 * x + b1) (a2 * x + b2) :=
      mul_le_mul_of_nonneg_left (le_max_right _ _) ht0
    have hy : (1 - t) * (a2 * y + b2) ≤ (1 - t) * max (a1 * y + b1) (a2 * y + b2) :=
      mul_le_mul_of_nonneg_left (le_max_right _ _) h1t
    linarith

/-- Exact tropical rational decomposition of real identity: `ReLU(z) - ReLU(-z) = z`. -/
theorem relu_eq_tropical_diff (z : ℝ) :
    max z 0 - max (-z) 0 = z := by
  rcases le_total z 0 with hz | hz
  · have hz1 : max z 0 = 0 := max_eq_right hz
    have hz2 : max (-z) 0 = -z := max_eq_left (neg_nonneg.mpr hz)
    linarith
  · have hz1 : max z 0 = z := max_eq_left hz
    have hz2 : max (-z) 0 = 0 := max_eq_right (neg_nonpos.mpr hz)
    linarith

/-- 1-Lipschitz routing stability of tropical max aggregation under input perturbations. -/
theorem tropical_max_lipschitz (u1 u2 v1 v2 : ℝ) :
    |max u1 u2 - max v1 v2| ≤ max |u1 - v1| |u2 - v2| := by
  have h1 : |u1 - v1| ≤ max |u1 - v1| |u2 - v2| := le_max_left _ _
  have h2 : |u2 - v2| ≤ max |u1 - v1| |u2 - v2| := le_max_right _ _
  rcases abs_le.mp h1 with ⟨hu1l, hu1r⟩
  rcases abs_le.mp h2 with ⟨hu2l, hu2r⟩
  refine abs_le.mpr ⟨?_, ?_⟩
  · have hv : max v1 v2 ≤ max u1 u2 + max |u1 - v1| |u2 - v2| := by
      refine max_le ?_ ?_
      · have : u1 ≤ max u1 u2 := le_max_left _ _
        linarith
      · have : u2 ≤ max u1 u2 := le_max_right _ _
        linarith
    linarith
  · have hu : max u1 u2 ≤ max v1 v2 + max |u1 - v1| |u2 - v2| := by
      refine max_le ?_ ?_
      · have : v1 ≤ max v1 v2 := le_max_left _ _
        linarith
      · have : v2 ≤ max v1 v2 := le_max_right _ _
        linarith
    linarith

end Weft.TropicalPolytope
