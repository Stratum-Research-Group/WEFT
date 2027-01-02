import Mathlib

/-!
  # Formal Verification of MotivicGaloisSimdRecurrenceInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  SIMD-parallel linear state-space scan (Blelloch associative prefix scan):
  associativity of affine state transitions `(a₂, b₂) ∘ (a₁, b₁) = (a₂ a₁, a₂ b₁ + b₂)`,
  identity element `(1, 0)`, and spectral decay stability.
-/

namespace Stratum.Universal.MotivicGaloisSimdRecurrenceInvariants

/-- Affine linear recurrence operator `h ↦ a * h + b` represented as `(a, b)`. -/
structure AffineOp where
  a : ℝ
  b : ℝ

/-- Associative composition of affine state-transition operators. -/
def compAffine (op₂ op₁ : AffineOp) : AffineOp :=
  { a := op₂.a * op₁.a
    b := op₂.a * op₁.b + op₂.b }

/-- Identity affine operator `(1, 0)`. -/
def idAffine : AffineOp :=
  { a := 1, b := 0 }

theorem compAffine_assoc (op₃ op₂ op₁ : AffineOp) :
    compAffine (compAffine op₃ op₂) op₁ = compAffine op₃ (compAffine op₂ op₁) := by
  unfold compAffine
  dsimp only
  congr 1 <;> ring

theorem compAffine_id_left (op : AffineOp) :
    compAffine idAffine op = op := by
  cases op
  unfold compAffine idAffine
  dsimp only
  congr 1 <;> ring

theorem compAffine_id_right (op : AffineOp) :
    compAffine op idAffine = op := by
  cases op
  unfold compAffine idAffine
  dsimp only
  congr 1 <;> ring

theorem compAffine_contraction {op₂ op₁ : AffineOp}
    (h1 : |op₁.a| ≤ 1) (h2 : |op₂.a| ≤ 1) :
    |(compAffine op₂ op₁).a| ≤ 1 := by
  unfold compAffine
  dsimp only
  rw [abs_mul]
  exact mul_le_one₀ h2 (abs_nonneg _) h1

end Stratum.Universal.MotivicGaloisSimdRecurrenceInvariants
