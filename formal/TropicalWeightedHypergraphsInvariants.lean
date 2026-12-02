import Mathlib

/-!
  # Formal Verification of TropicalWeightedHypergraphsInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of weighted hypergraph KV-cache topology:
  non-negativity of vertex degrees, total-weight upper bounds, and the
  exact weighted hypergraph handshaking identity
  `∑_v deg(v) = ∑_e |e| * w(e)`.
-/

namespace Stratum.Universal.TropicalWeightedHypergraphsInvariants

/-- Weighted hypergraph with `n` vertices and `m` non-negative hyperedges. -/
structure WeightedHypergraph (n m : ℕ) where
  inc : Fin m → Fin n → Bool
  edgeWeight : Fin m → ℝ
  h_w : ∀ e, 0 ≤ edgeWeight e

/-- Weighted degree of vertex `v` across all incident hyperedges. -/
def vertexDegree {n m : ℕ} (H : WeightedHypergraph n m) (v : Fin n) : ℝ :=
  ∑ e : Fin m, if H.inc e v then H.edgeWeight e else 0

/-- Total weight across all hyperedges in `H`. -/
def totalHyperedgeWeight {n m : ℕ} (H : WeightedHypergraph n m) : ℝ :=
  ∑ e : Fin m, H.edgeWeight e

/-- Cardinality `|e|` of hyperedge `e`. -/
def hyperedgeCard {n m : ℕ} (H : WeightedHypergraph n m) (e : Fin m) : ℕ :=
  (Finset.univ.filter fun v => H.inc e v = true).card

/-- Every vertex degree is non-negative. -/
theorem vertexDegree_nonneg {n m : ℕ} (H : WeightedHypergraph n m) (v : Fin n) :
    0 ≤ vertexDegree H v := by
  unfold vertexDegree
  refine Finset.sum_nonneg fun e _ => ?_
  cases H.inc e v <;> simp [H.h_w e]

/-- Every vertex degree is bounded above by the total hyperedge weight. -/
theorem vertexDegree_le_total {n m : ℕ} (H : WeightedHypergraph n m) (v : Fin n) :
    vertexDegree H v ≤ totalHyperedgeWeight H := by
  unfold vertexDegree totalHyperedgeWeight
  refine Finset.sum_le_sum fun e _ => ?_
  cases H.inc e v <;> simp [H.h_w e]

/-- Weighted hypergraph handshaking theorem: `∑_v deg(v) = ∑_e |e| * w(e)`. -/
theorem hypergraph_degree_sum_eq {n m : ℕ} (H : WeightedHypergraph n m) :
    ∑ v : Fin n, vertexDegree H v =
      ∑ e : Fin m, (hyperedgeCard H e : ℝ) * H.edgeWeight e := by
  unfold vertexDegree hyperedgeCard
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun e _ => ?_
  have h_filter : ∑ v : Fin n, (if H.inc e v = true then H.edgeWeight e else 0) =
      ∑ _v ∈ Finset.univ.filter (fun v : Fin n => H.inc e v = true), H.edgeWeight e := by
    rw [← Finset.sum_filter_add_sum_filter_not Finset.univ (fun v : Fin n => H.inc e v = true)]
    have h_zero : ∑ v ∈ Finset.univ.filter (fun v : Fin n => ¬(H.inc e v = true)),
        (if H.inc e v = true then H.edgeWeight e else 0) = 0 := by
      refine Finset.sum_eq_zero fun v hv => ?_
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hv
      simp [hv]
    rw [h_zero, add_zero]
    refine Finset.sum_congr rfl fun v hv => ?_
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hv
    simp [hv]
  rw [h_filter, Finset.sum_const, nsmul_eq_mul]

end Stratum.Universal.TropicalWeightedHypergraphsInvariants
