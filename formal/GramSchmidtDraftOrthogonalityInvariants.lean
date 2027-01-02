import Mathlib

/-!
  # Formal Verification of GramSchmidtDraftOrthogonalityInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of Gram-Schmidt draft orthogonalization:
  inner-product symmetry, squared-norm non-negativity, exact residual
  orthogonality `⟨u - proj_v(u), v⟩ = 0`, and Pythagorean norm contraction.
-/

namespace Stratum.Universal.GramSchmidtDraftOrthogonalityInvariants

/-- Euclidean inner product on `Fin n → ℝ`. -/
def innerProd {n : ℕ} (u v : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, u i * v i

/-- Squared Euclidean norm `‖u‖² = ⟨u, u⟩`. -/
def normSq {n : ℕ} (u : Fin n → ℝ) : ℝ :=
  innerProd u u

/-- Orthogonalized residual `u - (⟨u, v⟩ / ‖v‖²) * v`. -/
noncomputable def gsProject {n : ℕ} (u v : Fin n → ℝ) (i : Fin n) : ℝ :=
  u i - (innerProd u v / normSq v) * v i

/-- Euclidean inner product is symmetric. -/
theorem innerProd_comm {n : ℕ} (u v : Fin n → ℝ) :
    innerProd u v = innerProd v u := by
  unfold innerProd
  refine Finset.sum_congr rfl fun i _ => mul_comm (u i) (v i)

/-- Squared Euclidean norm is always non-negative. -/
theorem normSq_nonneg {n : ℕ} (u : Fin n → ℝ) :
    0 ≤ normSq u := by
  unfold normSq innerProd
  exact Finset.sum_nonneg fun i _ => mul_self_nonneg (u i)

/-- Gram-Schmidt projection produces a residual strictly orthogonal to `v` whenever `‖v‖² ≠ 0`. -/
theorem gsProject_orthogonal {n : ℕ} (u v : Fin n → ℝ) (hv : normSq v ≠ 0) :
    innerProd (gsProject u v) v = 0 := by
  unfold gsProject
  have h_expand : innerProd (fun i => u i - (innerProd u v / normSq v) * v i) v =
      innerProd u v - (innerProd u v / normSq v) * normSq v := by
    simp only [innerProd, normSq]
    simp_rw [sub_mul, Finset.sum_sub_distrib, mul_assoc, ← Finset.mul_sum]
  rw [h_expand, div_mul_cancel₀ _ hv, sub_self]

/-- Pythagorean contraction: `‖gsProject u v‖² ≤ ‖u‖²` whenever `‖v‖² ≠ 0`. -/
theorem gsProject_norm_contraction {n : ℕ} (u v : Fin n → ℝ) (hv : normSq v ≠ 0) :
    normSq (gsProject u v) ≤ normSq u := by
  have h_pyth : normSq (gsProject u v) =
      normSq u - (innerProd u v) ^ 2 / normSq v := by
    unfold normSq innerProd gsProject
    have h1 : ∑ i : Fin n, (u i - (innerProd u v / normSq v) * v i) *
          (u i - (innerProd u v / normSq v) * v i) =
        (∑ i : Fin n, u i * u i) -
          2 * (innerProd u v / normSq v) * (∑ i : Fin n, u i * v i) +
          (innerProd u v / normSq v) ^ 2 * (∑ i : Fin n, v i * v i) := by
      simp_rw [Finset.mul_sum]
      rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      ring
    rw [h1]
    change normSq u - 2 * (innerProd u v / normSq v) * innerProd u v +
        (innerProd u v / normSq v) ^ 2 * normSq v =
      normSq u - (innerProd u v) ^ 2 / normSq v
    field_simp [hv]
    ring
  rw [h_pyth]
  have h_nonneg : 0 ≤ (innerProd u v) ^ 2 / normSq v :=
    div_nonneg (sq_nonneg _) (normSq_nonneg v)
  linarith

end Stratum.Universal.GramSchmidtDraftOrthogonalityInvariants
