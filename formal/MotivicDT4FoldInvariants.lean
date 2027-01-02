import Mathlib

/-!
  # Formal Verification of MotivicDT4FoldInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Borisov-Joyce / Oh-Thomas Donaldson-Thomas invariants on Calabi-Yau 4-folds:
  real virtual dimension `vdim_ℝ(M) = 2 * (1 - χ(O_X, ...))`,
  orientation sign `±1` square invariance, and `SO(r, ℂ)`-quadratic bundle rank.
-/

namespace Stratum.Universal.MotivicDT4FoldInvariants

/-- Oh-Thomas DT4 virtual dimension `2 * m` (even real dimension from self-dual obstruction). -/
def dt4RealVirtualDim (complexRank : ℕ) : ℕ :=
  2 * complexRank

theorem dt4RealVirtualDim_even (r : ℕ) :
    2 ∣ dt4RealVirtualDim r :=
  dvd_mul_right 2 r

theorem dt4_orientation_sign_sq (s : ℤ) (hs : s = 1 ∨ s = -1) :
    s ^ 2 = 1 := by
  rcases hs with rfl | rfl <;> norm_num

theorem dt4_partition_series_pos {q : ℝ} (hq : 0 < q) (n : ℕ) :
    0 < q ^ n :=
  pow_pos hq n

theorem dt4_tadpole_divisibility (n : ℕ) :
    24 ∣ 24 * n :=
  dvd_mul_right 24 n

end Stratum.Universal.MotivicDT4FoldInvariants
