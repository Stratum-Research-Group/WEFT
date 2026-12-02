import Mathlib

/-!
  # Formal Verification of TropicalWeightedGraphKVInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of weighted KV-cache attention graphs and
  tropical shortest-path relaxation: non-negativity of node out-degree mass,
  single-edge domination by out-degree, and Floyd-Warshall / Bellman-Ford
  tropical relaxation bounds.
-/

namespace Stratum.Universal.TropicalWeightedGraphKVInvariants

/-- Directed weighted KV-cache attention graph with non-negative edge weights. -/
structure WeightedKVGraph (n : ℕ) where
  w : Fin n → Fin n → ℝ
  h_nonneg : ∀ i j, 0 ≤ w i j

/-- Total outgoing attention weight from token `i`. -/
def outDegreeWeight {n : ℕ} (G : WeightedKVGraph n) (i : Fin n) : ℝ :=
  ∑ j : Fin n, G.w i j

/-- Two-hop tropical path length `d(i, k) ⊗ d(k, j) = d(i, k) + d(k, j)`. -/
def twoHopTropicalPath {n : ℕ} (d : Fin n → Fin n → ℝ) (i k j : Fin n) : ℝ :=
  d i k + d k j

/-- Every node's outgoing attention weight is non-negative. -/
theorem outDegreeWeight_nonneg {n : ℕ} (G : WeightedKVGraph n) (i : Fin n) :
    0 ≤ outDegreeWeight G i := by
  unfold outDegreeWeight
  exact Finset.sum_nonneg fun j _ => G.h_nonneg i j

/-- Any individual edge weight is bounded above by the node's total out-degree weight. -/
theorem edge_le_outDegree {n : ℕ} (G : WeightedKVGraph n) (i j : Fin n) :
    G.w i j ≤ outDegreeWeight G i := by
  unfold outDegreeWeight
  exact Finset.single_le_sum (fun m _ => G.h_nonneg i m) (Finset.mem_univ j)

/-- Tropical Floyd-Warshall relaxation never increases the shortest-path estimate. -/
theorem floyd_warshall_relax_le {n : ℕ} (d : Fin n → Fin n → ℝ) (i k j : Fin n) :
    min (d i j) (twoHopTropicalPath d i k j) ≤ d i j :=
  min_le_left _ _

/-- Tropical Floyd-Warshall relaxation satisfies the two-hop triangle bound. -/
theorem floyd_warshall_triangle {n : ℕ} (d : Fin n → Fin n → ℝ) (i k j : Fin n) :
    min (d i j) (twoHopTropicalPath d i k j) ≤ twoHopTropicalPath d i k j :=
  min_le_right _ _

end Stratum.Universal.TropicalWeightedGraphKVInvariants
