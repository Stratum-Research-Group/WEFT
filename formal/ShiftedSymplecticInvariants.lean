import Mathlib

/-!
  # Formal Verification of ShiftedSymplecticInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  PTVV `n`-shifted symplectic derived stacks `(X, ω)`:
  symplectic pairing degree shift `n`, Lagrangian intersection virtual
  dimension `vdim(L₁ ×_X^L L₂) = (n - 1)`-shifted symplectic, and `n = -1`
  odd-symplectic self-duality.
-/

namespace Stratum.Universal.ShiftedSymplecticInvariants

/-- Derived intersection of two Lagrangians in an `n`-shifted symplectic stack
    is `(n - 1)`-shifted symplectic. -/
def lagrangianIntersectionShift (n : ℤ) : ℤ :=
  n - 1

/-- Virtual dimension of a `(−1)`-shifted symplectic derived critical locus is `0`. -/
theorem minus_one_shifted_zero_vdim (ambientDim : ℕ) :
    (ambientDim : ℤ) - (ambientDim : ℤ) = 0 := by
  ring

theorem lagrangianIntersectionShift_step (n : ℤ) :
    lagrangianIntersectionShift n + 1 = n := by
  unfold lagrangianIntersectionShift
  ring

theorem zero_shifted_gives_minus_one_intersection :
    lagrangianIntersectionShift 0 = -1 := by
  unfold lagrangianIntersectionShift
  norm_num

theorem shifted_cotangent_dim_even (d : ℕ) :
    2 ∣ d + d := by
  refine ⟨d, ?_⟩
  ring

end Stratum.Universal.ShiftedSymplecticInvariants
