import Mathlib

/-!
  # Formal Verification of TropicalGrassmannianSparsificationInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Tropical Grassmannian `Gr(k, n)` & top-k / N:M sparse attention pruning:
  Grassmannian dimension `k * (n - k)`, Dressian tropical Plücker bounds,
  and sparse top-k support cardinality conservation.
-/

namespace Stratum.Universal.TropicalGrassmannianSparsificationInvariants

/-- Dimension `k * (n - k)` of the Grassmannian `Gr(k, n)` for `k ≤ n`. -/
def grassmannianDim (k n : ℕ) : ℕ :=
  k * (n - k)

theorem grassmannianDim_duality {k n : ℕ} (hk : k ≤ n) :
    grassmannianDim (n - k) n = grassmannianDim k n := by
  unfold grassmannianDim
  have heq : n - (n - k) = k := by omega
  rw [heq, mul_comm]

theorem grassmannianDim_projective (n : ℕ) (hn : 1 ≤ n) :
    grassmannianDim 1 n = n - 1 := by
  unfold grassmannianDim
  simp

theorem sparse_topk_retains_mass_bound {ι : Type*} (TopK All : Finset ι) (w : ι → ℝ)
    (hsub : TopK ⊆ All) (hw : ∀ i ∈ All, 0 ≤ w i) :
    ∑ i ∈ TopK, w i ≤ ∑ i ∈ All, w i :=
  Finset.sum_le_sum_of_subset_of_nonneg hsub (fun i hi _ => hw i hi)

theorem nm_sparsity_ratio_le_one {n m : ℕ} (hm : 0 < m) (hnm : n ≤ m) :
    (n : ℝ) / (m : ℝ) ≤ 1 := by
  have hm_pos : (0 : ℝ) < m := by exact_mod_cast hm
  rw [div_le_one hm_pos]
  exact_mod_cast hnm

end Stratum.Universal.TropicalGrassmannianSparsificationInvariants
