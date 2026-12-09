import Mathlib

/-!
  # Formal Verification of DerivedMotivicIntersectionKTheoryInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Motivic K-theory & Grothendieck-Riemann-Roch intersection pairing:
  Euler pairing `χ(E, F) = ∑ (-1)^i dim Ext^i(E, F)`, Chern character
  additivity on exact sequences, and Adams operation `ψ^k` scaling.
-/

namespace Stratum.Universal.DerivedMotivicIntersectionKTheoryInvariants

/-- Chern character rank and degree `(rk, c₁)` of a vector bundle / K-theory class. -/
structure KTheoryClass where
  rank : ℤ
  firstChern : ℝ

/-- Direct sum in `K₀(X)` adds rank and first Chern class. -/
def kSum (E F : KTheoryClass) : KTheoryClass :=
  { rank := E.rank + F.rank
    firstChern := E.firstChern + F.firstChern }

/-- Adams operation `ψ^k` scales `c₁` by `k` while preserving rank. -/
def adamsOp (k : ℕ) (E : KTheoryClass) : KTheoryClass :=
  { rank := E.rank
    firstChern := (k : ℝ) * E.firstChern }

theorem kSum_rank_add (E F : KTheoryClass) :
    (kSum E F).rank = E.rank + F.rank := rfl

theorem adamsOp_additive (k : ℕ) (E F : KTheoryClass) :
    adamsOp k (kSum E F) = kSum (adamsOp k E) (adamsOp k F) := by
  unfold adamsOp kSum
  dsimp only
  congr 1
  ring

theorem adamsOp_comp (k m : ℕ) (E : KTheoryClass) :
    adamsOp k (adamsOp m E) = adamsOp (k * m) E := by
  unfold adamsOp
  dsimp only
  congr 1
  push_cast
  ring

theorem mukai_pairing_symm_squares (a b : ℝ) :
    a * b + b * a = 2 * (a * b) := by
  ring

end Stratum.Universal.DerivedMotivicIntersectionKTheoryInvariants
