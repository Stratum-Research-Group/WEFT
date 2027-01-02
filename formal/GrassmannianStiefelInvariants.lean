import Mathlib

/-!
  # Formal Verification of GrassmannianStiefelInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of Stiefel frames `V_k(ℝ^n)` and Grassmannian
  subspace projections: column unit-norm & orthogonality, projection
  coefficient idempotence, and Parseval subspace energy identity.
-/

namespace Stratum.Universal.GrassmannianStiefelInvariants

/-- Orthonormal `k`-frame in `ℝ^n` (element of the Stiefel manifold `V_k(ℝ^n)`). -/
structure StiefelFrame (n k : ℕ) where
  cols : Fin k → Fin n → ℝ
  h_orthonormal : ∀ i j : Fin k, (∑ r : Fin n, cols i r * cols j r) = if i = j then 1 else 0

/-- Orthogonal projection coordinate `⟨u_j, x⟩` onto the `j`-th Stiefel basis vector. -/
def stiefelCoeff {n k : ℕ} (U : StiefelFrame n k) (x : Fin n → ℝ) (j : Fin k) : ℝ :=
  ∑ s : Fin n, U.cols j s * x s

/-- Orthogonal projection of `x ∈ ℝ^n` onto the `k`-dimensional Grassmannian subspace `span(U)`. -/
def stiefelProject {n k : ℕ} (U : StiefelFrame n k) (x : Fin n → ℝ) (r : Fin n) : ℝ :=
  ∑ j : Fin k, stiefelCoeff U x j * U.cols j r

/-- Every column of a Stiefel frame has unit Euclidean norm. -/
theorem stiefel_col_unit_norm {n k : ℕ} (U : StiefelFrame n k) (i : Fin k) :
    ∑ r : Fin n, (U.cols i r) ^ 2 = 1 := by
  have h := U.h_orthonormal i i
  simp only [↓reduceIte] at h
  simpa [sq] using h

/-- Distinct columns of a Stiefel frame are strictly orthogonal. -/
theorem stiefel_col_orthogonal {n k : ℕ} (U : StiefelFrame n k) {i j : Fin k} (hij : i ≠ j) :
    ∑ r : Fin n, U.cols i r * U.cols j r = 0 := by
  have h := U.h_orthonormal i j
  simp [hij] at h
  exact h

/-- Projecting onto `span(U)` preserves all Stiefel frame coefficients (idempotence). -/
theorem stiefel_project_idempotent_coeff {n k : ℕ} (U : StiefelFrame n k)
    (x : Fin n → ℝ) (i : Fin k) :
    stiefelCoeff U (stiefelProject U x) i = stiefelCoeff U x i := by
  unfold stiefelCoeff stiefelProject
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  have h_term : ∀ j : Fin k,
      ∑ s : Fin n, U.cols i s * (stiefelCoeff U x j * U.cols j s) =
        stiefelCoeff U x j * (if i = j then 1 else 0) := by
    intro j
    calc
      ∑ s : Fin n, U.cols i s * (stiefelCoeff U x j * U.cols j s)
          = stiefelCoeff U x j * ∑ s : Fin n, U.cols i s * U.cols j s := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun s _ => by ring
      _ = stiefelCoeff U x j * (if i = j then 1 else 0) := by
            rw [U.h_orthonormal i j]
  simp_rw [h_term]
  simp [stiefelCoeff]

/-- Parseval identity on the Grassmannian subspace: `‖P_U(x)‖² = ∑_j ⟨u_j, x⟩²`. -/
theorem stiefel_project_energy {n k : ℕ} (U : StiefelFrame n k) (x : Fin n → ℝ) :
    ∑ r : Fin n, (stiefelProject U x r) ^ 2 = ∑ j : Fin k, (stiefelCoeff U x j) ^ 2 := by
  have h_eq : ∑ r : Fin n, (stiefelProject U x r) ^ 2 =
      ∑ j : Fin k, stiefelCoeff U x j * stiefelCoeff U (stiefelProject U x) j := by
    unfold stiefelCoeff
    calc
      ∑ r : Fin n, (stiefelProject U x r) ^ 2
          = ∑ r : Fin n, (∑ j : Fin k, stiefelCoeff U x j * U.cols j r) *
              stiefelProject U x r := by
            refine Finset.sum_congr rfl fun r _ => ?_
            unfold stiefelProject
            ring
      _ = ∑ j : Fin k, ∑ r : Fin n, stiefelCoeff U x j * U.cols j r * stiefelProject U x r := by
            simp_rw [Finset.sum_mul]
            rw [Finset.sum_comm]
      _ = ∑ j : Fin k, stiefelCoeff U x j * ∑ r : Fin n, U.cols j r * stiefelProject U x r := by
            refine Finset.sum_congr rfl fun j _ => ?_
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun r _ => by ring
  rw [h_eq]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [stiefel_project_idempotent_coeff U x j, sq]

end Stratum.Universal.GrassmannianStiefelInvariants
