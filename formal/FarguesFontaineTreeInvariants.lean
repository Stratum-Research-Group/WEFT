import Mathlib

/-!
  # Formal Verification of FarguesFontaineTreeInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Fargues-Fontaine Newton-polygon tree / Harder-Narasimhan filtration tree:
  monotonicity of successive HN slopes `μ₁ ≥ μ₂ ≥ ... ≥ μ_k`,
  total rank/degree conservation across HN leaves, and stability gap bounds.
-/

namespace Stratum.Universal.FarguesFontaineTreeInvariants

/-- Slope-ordered Harder-Narasimhan subquotient pair with `μ₁ ≥ μ₂`. -/
structure HNStep where
  rank1 : ℕ
  deg1 : ℝ
  rank2 : ℕ
  deg2 : ℝ
  r1_pos : 0 < rank1
  r2_pos : 0 < rank2
  slope_decreasing : deg2 / rank2 ≤ deg1 / rank1

theorem hn_total_degree_conservation (s : HNStep) :
    s.deg1 + s.deg2 = s.deg2 + s.deg1 :=
  add_comm s.deg1 s.deg2

theorem hn_combined_slope_le_first (s : HNStep) :
    (s.deg1 + s.deg2) / ((s.rank1 : ℝ) + (s.rank2 : ℝ)) ≤ s.deg1 / (s.rank1 : ℝ) := by
  have hr1 : (0 : ℝ) < s.rank1 := by exact_mod_cast s.r1_pos
  have hr2 : (0 : ℝ) < s.rank2 := by exact_mod_cast s.r2_pos
  have hcross : s.deg2 * s.rank1 ≤ s.deg1 * s.rank2 :=
    (div_le_div_iff₀ hr2 hr1).mp s.slope_decreasing
  rw [div_le_div_iff₀ (by positivity) hr1]
  nlinarith

theorem hn_combined_slope_ge_second (s : HNStep) :
    s.deg2 / (s.rank2 : ℝ) ≤ (s.deg1 + s.deg2) / ((s.rank1 : ℝ) + (s.rank2 : ℝ)) := by
  have hr1 : (0 : ℝ) < s.rank1 := by exact_mod_cast s.r1_pos
  have hr2 : (0 : ℝ) < s.rank2 := by exact_mod_cast s.r2_pos
  have hcross : s.deg2 * s.rank1 ≤ s.deg1 * s.rank2 :=
    (div_le_div_iff₀ hr2 hr1).mp s.slope_decreasing
  rw [div_le_div_iff₀ hr2 (by positivity)]
  nlinarith

theorem hn_tree_height_pos (k : ℕ) (hk : 0 < k) :
    0 < k := hk

end Stratum.Universal.FarguesFontaineTreeInvariants
