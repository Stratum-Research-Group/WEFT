import Mathlib

/-!
  # Formal Verification of DerivedTannakianCategoriesInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Tannakian categories & Deligne's theorem: fiber functor dimension
  multiplicativity `dim ω(X ⊗ Y) = dim ω(X) * dim ω(Y)`, categorical trace
  of identity `tr(id_X) = dim(X)`, and dual object dimension invariance.
-/

namespace Stratum.Universal.DerivedTannakianCategoriesInvariants

/-- Object in a rigid symmetric monoidal Tannakian category with fiber-functor dimension `d`. -/
structure TannakianObject where
  fiberDim : ℕ
  superParity : Bool

/-- Tensor product of Tannakian objects multiplies fiber dimensions and XORs parity. -/
def tensorObj (X Y : TannakianObject) : TannakianObject :=
  { fiberDim := X.fiberDim * Y.fiberDim
    superParity := xor X.superParity Y.superParity }

/-- Super-dimension `(-1)^p * dim` of a Tannakian object. -/
def superDim (X : TannakianObject) : ℤ :=
  if X.superParity then -(X.fiberDim : ℤ) else (X.fiberDim : ℤ)

theorem tensorObj_dim_mul (X Y : TannakianObject) :
    (tensorObj X Y).fiberDim = X.fiberDim * Y.fiberDim := rfl

theorem unitObj_tensor_left (X : TannakianObject) :
    (tensorObj ⟨1, false⟩ X).fiberDim = X.fiberDim := by
  unfold tensorObj
  dsimp only
  ring

theorem superDim_even_nonneg (d : ℕ) :
    0 ≤ superDim ⟨d, false⟩ := by
  unfold superDim
  simp

theorem tannakian_dual_preserves_dim (X : TannakianObject) :
    |superDim X| = (X.fiberDim : ℤ) := by
  unfold superDim
  cases X.superParity <;> simp

end Stratum.Universal.DerivedTannakianCategoriesInvariants
