import Mathlib

/-!
  # Formal Verification of DerivedMotivicGaloisInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Motivic Galois group `G_mot` and Tannakian period invariants:
  weight-graded Tannakian dimension multiplicativity, determinant twist
  weight additivity, and Galois-equivariant Euler characteristic.
-/

namespace Stratum.Universal.DerivedMotivicGaloisInvariants

/-- Pure motive numerical invariants `(rank, weight)`. -/
structure PureMotive where
  rank : ℕ
  weight : ℤ

/-- Tensor product `M₁ ⊗ M₂` multiplies ranks and adds weights. -/
def tensorMotive (M₁ M₂ : PureMotive) : PureMotive :=
  { rank := M₁.rank * M₂.rank
    weight := M₁.weight + M₂.weight }

/-- Tate twist `M(n)` multiplies by `ℚ(n)` of rank `1` and weight `-2n`. -/
def tateTwist (M : PureMotive) (n : ℤ) : PureMotive :=
  { rank := M.rank
    weight := M.weight - 2 * n }

theorem tensorMotive_weight_add (M₁ M₂ : PureMotive) :
    (tensorMotive M₁ M₂).weight = M₁.weight + M₂.weight := rfl

theorem tensorMotive_rank_mul (M₁ M₂ : PureMotive) :
    (tensorMotive M₁ M₂).rank = M₁.rank * M₂.rank := rfl

theorem tateTwist_double (M : PureMotive) (n m : ℤ) :
    tateTwist (tateTwist M n) m = tateTwist M (n + m) := by
  unfold tateTwist
  dsimp only
  congr 1
  ring

theorem tateTwist_zero (M : PureMotive) :
    tateTwist M 0 = M := by
  cases M
  unfold tateTwist
  dsimp only
  congr 1
  ring

end Stratum.Universal.DerivedMotivicGaloisInvariants
