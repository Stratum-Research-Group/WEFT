import Mathlib

/-!
  # Formal Verification of OptimalTransportWassersteinInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of discrete optimal transport & Wasserstein cost:
  non-negativity of transport cost, cost-matrix monotonicity, zero-cost identity,
  and uniform cost upper-bound in terms of total transported mass.
-/

namespace Stratum.Universal.OptimalTransportWassersteinInvariants

/-- Non-negative discrete transport coupling `P : Fin m → Fin n → ℝ`. -/
structure TransportPlan (m n : ℕ) where
  plan : Fin m → Fin n → ℝ
  h_nonneg : ∀ i j, 0 ≤ plan i j

/-- Total linear transport cost `∑ i j, P[i, j] * cost[i, j]`. -/
def transportCost {m n : ℕ} (cost : Fin m → Fin n → ℝ) (P : TransportPlan m n) : ℝ :=
  ∑ i : Fin m, ∑ j : Fin n, P.plan i j * cost i j

/-- Source row marginal mass at index `i`. -/
def rowMarginal {m n : ℕ} (P : TransportPlan m n) (i : Fin m) : ℝ :=
  ∑ j : Fin n, P.plan i j

/-- Transport cost is non-negative whenever the ground cost matrix is non-negative. -/
theorem transportCost_nonneg {m n : ℕ} (cost : Fin m → Fin n → ℝ) (P : TransportPlan m n)
    (hc : ∀ i j, 0 ≤ cost i j) :
    0 ≤ transportCost cost P := by
  unfold transportCost
  exact Finset.sum_nonneg fun i _ =>
    Finset.sum_nonneg fun j _ => mul_nonneg (P.h_nonneg i j) (hc i j)

/-- Transport cost is monotonic in the ground cost matrix. -/
theorem transportCost_mono {m n : ℕ} (cost₁ cost₂ : Fin m → Fin n → ℝ) (P : TransportPlan m n)
    (h_le : ∀ i j, cost₁ i j ≤ cost₂ i j) :
    transportCost cost₁ P ≤ transportCost cost₂ P := by
  unfold transportCost
  refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => ?_
  exact mul_le_mul_of_nonneg_left (h_le i j) (P.h_nonneg i j)

/-- Zero ground cost yields zero transport cost for any coupling `P`. -/
theorem transportCost_zero_cost {m n : ℕ} (P : TransportPlan m n) :
    transportCost (fun _ _ => 0) P = 0 := by
  unfold transportCost
  simp

/-- If `cost i j ≤ C` everywhere, total transport cost is bounded by `C * ∑ i, rowMarginal P i`. -/
theorem transportCost_upper_bound {m n : ℕ} (cost : Fin m → Fin n → ℝ) (P : TransportPlan m n)
    (C : ℝ) (hC : ∀ i j, cost i j ≤ C) :
    transportCost cost P ≤ C * ∑ i : Fin m, rowMarginal P i := by
  unfold transportCost rowMarginal
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun j _ => ?_
  rw [mul_comm C (P.plan i j)]
  exact mul_le_mul_of_nonneg_left (hC i j) (P.h_nonneg i j)

end Stratum.Universal.OptimalTransportWassersteinInvariants
