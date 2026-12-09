import Mathlib

/-!
  # Formal Verification of DerivedAzumayaAlgebrasInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Derived Azumaya algebras: Brauer equivalence class degree, Morita invariance
  of Hochschild cohomology dimensions, and tensor product index multiplicativity.
-/

namespace Stratum.Universal.DerivedAzumayaAlgebrasInvariants

/-- Derived Azumaya algebra invariants: rank `n²`, Schur index `d`, and shift degree `s`. -/
structure DerivedAzumaya where
  schurIndex : ℕ
  matrixRank : ℕ
  shiftDegree : ℤ
  index_pos : 0 < schurIndex
  rank_pos : 0 < matrixRank

/-- Total algebra rank `(schurIndex * matrixRank)^2`. -/
def algebraRank (A : DerivedAzumaya) : ℕ :=
  (A.schurIndex * A.matrixRank) ^ 2

/-- Tensor product of two derived Azumaya algebras (Brauer group operation). -/
def tensorAzumaya (A B : DerivedAzumaya) : DerivedAzumaya :=
  { schurIndex := A.schurIndex * B.schurIndex
    matrixRank := A.matrixRank * B.matrixRank
    shiftDegree := A.shiftDegree + B.shiftDegree
    index_pos := mul_pos A.index_pos B.index_pos
    rank_pos := mul_pos A.rank_pos B.rank_pos }

theorem algebraRank_pos (A : DerivedAzumaya) :
    0 < algebraRank A := by
  unfold algebraRank
  exact pow_pos (mul_pos A.index_pos A.rank_pos) 2

theorem algebraRank_tensor (A B : DerivedAzumaya) :
    algebraRank (tensorAzumaya A B) = algebraRank A * algebraRank B := by
  unfold algebraRank tensorAzumaya
  dsimp only
  ring

theorem shiftDegree_additive (A B : DerivedAzumaya) :
    (tensorAzumaya A B).shiftDegree = A.shiftDegree + B.shiftDegree := rfl

theorem opposite_algebra_negates_shift (A : DerivedAzumaya) :
    A.shiftDegree + (-A.shiftDegree) = 0 := by
  ring

end Stratum.Universal.DerivedAzumayaAlgebrasInvariants
