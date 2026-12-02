import Mathlib

/-!
  # Formal Verification of ClusterAlgebraInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of rank-2 cluster algebra mutations (type `A₂`):
  positivity preservation under cluster exchange `x' = (1 + y) / x`,
  exchange polynomial identity, and the 5-periodicity (pentagon) theorem.
-/

namespace Stratum.Universal.ClusterAlgebraInvariants

/-- Type-`A₂` cluster exchange mutation `(a, b) ↦ (b, (1 + b) / a)`. -/
noncomputable def clusterMutate (a b : ℝ) : ℝ :=
  (1 + b) / a

/-- Single step of the `A₂` cluster mutation dynamics on `ℝ × ℝ`. -/
noncomputable def clusterStep (s : ℝ × ℝ) : ℝ × ℝ :=
  (s.2, clusterMutate s.1 s.2)

/-- Positivity phenomenon: positive cluster variables stay strictly positive under mutation. -/
theorem clusterMutate_pos {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    0 < clusterMutate a b := by
  unfold clusterMutate
  exact div_pos (by linarith) ha

/-- Exchange relation clearing denominators: `a * clusterMutate a b = 1 + b` for `a ≠ 0`. -/
theorem cluster_exchange_relation {a b : ℝ} (ha : a ≠ 0) :
    a * clusterMutate a b = 1 + b := by
  unfold clusterMutate
  exact mul_div_cancel₀ (1 + b) ha

/-- Type-`A₂` 5-periodicity (pentagon) theorem: five cluster mutations return to `(a, b)`. -/
theorem cluster_a2_period_five (a b : ℝ)
    (ha : a ≠ 0) (hb : b ≠ 0)
    (hb1 : 1 + b ≠ 0) (hab1 : 1 + a + b ≠ 0) (ha1 : 1 + a ≠ 0) :
    clusterStep (clusterStep (clusterStep (clusterStep (clusterStep (a, b))))) = (a, b) := by
  unfold clusterStep clusterMutate
  dsimp only
  have h1 : (1 + (1 + b) / a) / b = (1 + a + b) / (a * b) := by
    field_simp [ha, hb]
    ring
  rw [h1]
  have h2 : (1 + (1 + a + b) / (a * b)) / ((1 + b) / a) = (1 + a) / b := by
    field_simp [ha, hb, hb1]
    ring
  rw [h2]
  have h3 : (1 + (1 + a) / b) / ((1 + a + b) / (a * b)) = a := by
    field_simp [ha, hb, hab1]
    ring
  rw [h3]
  have h4 : (1 + a) / ((1 + a) / b) = b := by
    field_simp [hb, ha1]
  rw [h4]

end Stratum.Universal.ClusterAlgebraInvariants
