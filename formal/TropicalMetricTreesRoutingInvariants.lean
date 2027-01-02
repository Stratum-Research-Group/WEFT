import Mathlib

/-!
  # Formal Verification of TropicalMetricTreesRoutingInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of tropical Hilbert/tree-routing metrics:
  reflexivity, symmetry, triangle inequality, and additive projective
  shift invariance of pairwise coordinate oscillation `|v[i] - v[j]|`.
-/

namespace Stratum.Universal.TropicalMetricTreesRoutingInvariants

/-- Pairwise tropical oscillation distance `|v[i] - v[j]|` between tree nodes `i, j`. -/
def tropOscillation {n : ℕ} (v : Fin n → ℝ) (i j : Fin n) : ℝ :=
  |v i - v j|

/-- Self-distance vanishes identically. -/
theorem tropOscillation_self {n : ℕ} (v : Fin n → ℝ) (i : Fin n) :
    tropOscillation v i i = 0 := by
  unfold tropOscillation
  simp

/-- Pairwise tropical oscillation distance is symmetric. -/
theorem tropOscillation_symm {n : ℕ} (v : Fin n → ℝ) (i j : Fin n) :
    tropOscillation v i j = tropOscillation v j i := by
  unfold tropOscillation
  exact abs_sub_comm (v i) (v j)

/-- Triangle inequality for tropical oscillation routing distance. -/
theorem tropOscillation_triangle {n : ℕ} (v : Fin n → ℝ) (i j k : Fin n) :
    tropOscillation v i k ≤ tropOscillation v i j + tropOscillation v j k := by
  unfold tropOscillation
  exact abs_sub_le (v i) (v j) (v k)

/-- Tropical projective invariance: shifting all coordinates by `c` leaves oscillation unchanged. -/
theorem tropOscillation_shift_invariant {n : ℕ} (v : Fin n → ℝ) (c : ℝ) (i j : Fin n) :
    tropOscillation (fun m => v m + c) i j = tropOscillation v i j := by
  unfold tropOscillation
  simp

end Stratum.Universal.TropicalMetricTreesRoutingInvariants
