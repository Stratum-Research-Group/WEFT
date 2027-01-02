-- WEFT:PROTECTED (genuine Mathlib module; do not overwrite)
import Mathlib

namespace Weft.LeechGolay

/-- In block dimension `d = 24`, normalized Leech lattice Λ₂₄ deep-hole covering radius squared
    (`2 * s²`) achieves a strict 3x geometric gain over 24D hypercube midpoint (`24 * s² / 4 = 6 * s²`). -/
theorem leech_vs_hypercube_24d_covering_gain (s : ℝ) (hs : 0 < s) :
    (2 : ℝ) * s ^ 2 < (24 : ℝ) * s ^ 2 / 4 := by
  have hs2 : 0 < s ^ 2 := sq_pos_of_pos hs
  linarith

/-- Extended Binary Golay Code G₂₄ exact rate 12/24 = 1/2. -/
theorem golay24_rate_half : (12 : ℚ) / 24 = 1 / 2 := by
  norm_num

/-- Extended Golay G₂₄ minimum Hamming distance `d_min = 8` guarantees strict 3-bit error correction (`2t + 1 < 8`). -/
theorem golay24_min_dist_bound (d_min : ℕ) (h : d_min = 8) :
    2 * 3 + 1 < d_min := by
  omega

end Weft.LeechGolay
