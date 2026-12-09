import Mathlib

/-!
  # Formal Verification of AtiyahSingerIndexInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Fredholm / elliptic operator analytic index, adjoint sign flip,
  direct-sum additivity, and Euler characteristic magnitude bound.
-/

namespace Stratum.Universal.AtiyahSingerIndexInvariants

/-- Fredholm / elliptic operator data with finite-dimensional kernel and cokernel. -/
structure EllipticOperator where
  kerDim : ℕ
  cokerDim : ℕ

/-- Analytic Fredholm index `ind(D) = dim ker(D) - dim coker(D)`. -/
def analyticIndex (D : EllipticOperator) : ℤ :=
  (D.kerDim : ℤ) - (D.cokerDim : ℤ)

/-- Formal adjoint `D*` swaps kernel and cokernel dimensions. -/
def adjoint (D : EllipticOperator) : EllipticOperator :=
  { kerDim := D.cokerDim
    cokerDim := D.kerDim }

/-- Direct sum `D₁ ⊕ D₂` sums kernel and cokernel dimensions. -/
def directSum (D₁ D₂ : EllipticOperator) : EllipticOperator :=
  { kerDim := D₁.kerDim + D₂.kerDim
    cokerDim := D₁.cokerDim + D₂.cokerDim }

theorem analyticIndex_adjoint (D : EllipticOperator) :
    analyticIndex (adjoint D) = -analyticIndex D := by
  unfold analyticIndex adjoint
  dsimp only
  ring

theorem analyticIndex_directSum (D₁ D₂ : EllipticOperator) :
    analyticIndex (directSum D₁ D₂) = analyticIndex D₁ + analyticIndex D₂ := by
  unfold analyticIndex directSum
  dsimp only
  push_cast
  ring

theorem analyticIndex_abs_le_total (D : EllipticOperator) :
    |analyticIndex D| ≤ (D.kerDim : ℤ) + (D.cokerDim : ℤ) := by
  unfold analyticIndex
  have h1 : (D.kerDim : ℤ) - (D.cokerDim : ℤ) ≤ (D.kerDim : ℤ) + (D.cokerDim : ℤ) := by
    omega
  have h2 : -((D.kerDim : ℤ) + (D.cokerDim : ℤ)) ≤ (D.kerDim : ℤ) - (D.cokerDim : ℤ) := by
    omega
  exact abs_le.mpr ⟨h2, h1⟩

theorem selfAdjoint_index_zero (D : EllipticOperator) (h : D.kerDim = D.cokerDim) :
    analyticIndex D = 0 := by
  unfold analyticIndex
  rw [h]
  ring

end Stratum.Universal.AtiyahSingerIndexInvariants
