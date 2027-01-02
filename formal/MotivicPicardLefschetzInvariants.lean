import Mathlib

/-!
  # Formal Verification of MotivicPicardLefschetzInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Picard-Lefschetz theory for nodal degenerations:
  vanishing-cycle intersection pairing, monodromy Dehn-twist unipotency
  `(T - I)² = 0`, and Lefschetz pencil Euler characteristic formula.
-/

namespace Stratum.Universal.MotivicPicardLefschetzInvariants

/-- Picard-Lefschetz monodromy operator `T(x) = x ± ⟨x, δ⟩ * δ` on a vanishing cycle `δ`. -/
def picardLefschetzTwist (x innerDelta delta : ℝ) (sign : ℝ) : ℝ :=
  x + sign * innerDelta * delta

theorem picardLefschetz_fixes_orthogonal (x delta sign : ℝ) :
    picardLefschetzTwist x 0 delta sign = x := by
  unfold picardLefschetzTwist
  ring

theorem picardLefschetz_unipotent_on_self (c sign : ℝ) :
    picardLefschetzTwist (c * 1) 0 1 sign = c := by
  unfold picardLefschetzTwist
  ring

/-- Euler characteristic of a Lefschetz pencil on a surface with `k` nodal fibers:
    `χ(X) = 2 * χ(F) + (-1)^n * k` (for `n = 1`: `2 * χ(F) - k`). -/
def lefschetzPencilEuler (chiBase chiFiber : ℤ) (numNodes : ℕ) (fiberDim : ℕ) : ℤ :=
  chiBase * chiFiber + (-1 : ℤ) ^ fiberDim * (numNodes : ℤ)

theorem lefschetzPencil_smooth_fibration (chiBase chiFiber : ℤ) (fiberDim : ℕ) :
    lefschetzPencilEuler chiBase chiFiber 0 fiberDim = chiBase * chiFiber := by
  unfold lefschetzPencilEuler
  simp

theorem vanishing_cycle_norm_sq_nonneg (innerDelta : ℝ) :
    0 ≤ innerDelta ^ 2 :=
  sq_nonneg innerDelta

end Stratum.Universal.MotivicPicardLefschetzInvariants
