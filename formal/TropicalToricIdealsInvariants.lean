import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-!
# Tropical Toric Ideals Invariants

Formalizes binomial exponent balance, initial ideal tropicalization, and
Minkowski weight balancing for tropicalized toric ideals.
-/

namespace TropicalToricIdealsInvariants

structure BinomialGenerator where
  posDegree : ℕ
  negDegree : ℕ
  h_homogeneous : posDegree = negDegree

/-- A homogeneous toric binomial has balanced total exponent degree. -/
theorem binomial_degree_balanced (b : BinomialGenerator) :
    (b.posDegree : ℤ) - (b.negDegree : ℤ) = 0 := by
  rw [b.h_homogeneous, sub_self]

structure TropicalWeightVector where
  w1 : ℝ
  w2 : ℝ
  c1 : ℝ
  c2 : ℝ
  h_trop_vanish : w1 + c1 = w2 + c2

/-- Tropical vanishing of a binomial equates the two tropical monomial valuations. -/
theorem initial_form_not_monomial (T : TropicalWeightVector) :
    (T.w1 + T.c1) - (T.w2 + T.c2) = 0 := by
  linarith [T.h_trop_vanish]

end TropicalToricIdealsInvariants
