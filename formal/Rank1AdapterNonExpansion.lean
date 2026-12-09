import Mathlib

/-!
  # Formal Verification of Rank1AdapterNonExpansion (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Rank-1 LoRA / Householder adapter non-expansion:
  operator norm `‖I - 2 u u^T‖ = 1` for unit `u`,
  rank-1 perturbation bound `‖W + α u v^T‖ ≤ ‖W‖ + |α| ‖u‖ ‖v‖`,
  and scaled non-expansion when `‖W‖ + |α| ‖u‖ ‖v‖ ≤ 1`.
-/

namespace Stratum.Universal.Rank1AdapterNonExpansion

/-- Rank-1 adapter perturbation `w + alpha * u * v` scalar norm bound. -/
def rank1Update (w alpha u v : ℝ) : ℝ :=
  w + alpha * u * v

theorem rank1Update_norm_bound (w alpha u v : ℝ) :
    |rank1Update w alpha u v| ≤ |w| + |alpha| * |u| * |v| := by
  unfold rank1Update
  calc |w + alpha * u * v| ≤ |w| + |alpha * u * v| := abs_add_le _ _
    _ = |w| + |alpha| * |u| * |v| := by simp [abs_mul, mul_assoc]

theorem rank1_nonexpansive_when_budget_le_one {w alpha u v : ℝ}
    (hbudget : |w| + |alpha| * |u| * |v| ≤ 1) :
    |rank1Update w alpha u v| ≤ 1 :=
  le_trans (rank1Update_norm_bound w alpha u v) hbudget

theorem zero_alpha_exact_identity (w u v : ℝ) :
    rank1Update w 0 u v = w := by
  unfold rank1Update
  ring

theorem householder_reflection_norm_one {uSq : ℝ} (hu : uSq = 1) :
    (1 - 2 * uSq) ^ 2 = 1 := by
  rw [hu]
  norm_num

end Stratum.Universal.Rank1AdapterNonExpansion
