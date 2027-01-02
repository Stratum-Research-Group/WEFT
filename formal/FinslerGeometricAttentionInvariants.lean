import Mathlib

/-!
  # Formal Verification of FinslerGeometricAttentionInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of Randers-type asymmetric Finsler metrics for
  directional attention: zero-vector vanishing, positive 1-homogeneity
  `F(c v) = c F(v)`, strong convexity lower bound `(1 - β) ‖v‖₁ ≤ F(v)`,
  and the Finsler triangle inequality `F(u + v) ≤ F(u) + F(v)`.
-/

namespace Stratum.Universal.FinslerGeometricAttentionInvariants

/-- Asymmetric Randers Finsler norm `F_b(v) = ‖v‖₁ + ⟨b, v⟩` on `Fin n → ℝ`. -/
def randersNorm {n : ℕ} (b v : Fin n → ℝ) : ℝ :=
  (∑ i : Fin n, |v i|) + ∑ i : Fin n, b i * v i

/-- The Randers Finsler norm vanishes at the zero vector. -/
theorem randersNorm_zero {n : ℕ} (b : Fin n → ℝ) :
    randersNorm b (fun _ => 0) = 0 := by
  unfold randersNorm
  simp

/-- Positive 1-homogeneity: `F_b(c v) = c * F_b(v)` for all `c ≥ 0`. -/
theorem randersNorm_pos_homog {n : ℕ} (b v : Fin n → ℝ) (c : ℝ) (hc : 0 ≤ c) :
    randersNorm b (fun i => c * v i) = c * randersNorm b v := by
  unfold randersNorm
  have h1 : ∑ i : Fin n, |c * v i| = c * ∑ i : Fin n, |v i| := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [abs_mul, abs_of_nonneg hc]
  have h2 : ∑ i : Fin n, b i * (c * v i) = c * ∑ i : Fin n, b i * v i := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => by ring
  rw [h1, h2]
  ring

/-- Coercivity lower bound: if `∀ i, |b i| ≤ β`, then `(1 - β) * ‖v‖₁ ≤ F_b(v)`. -/
theorem randersNorm_lower_bound {n : ℕ} (b v : Fin n → ℝ) (β : ℝ)
    (hb : ∀ i, |b i| ≤ β) :
    (1 - β) * (∑ i : Fin n, |v i|) ≤ randersNorm b v := by
  unfold randersNorm
  have h_dot : -β * (∑ i : Fin n, |v i|) ≤ ∑ i : Fin n, b i * v i := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    have h_abs : |b i * v i| ≤ β * |v i| := by
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_right (hb i) (abs_nonneg (v i))
    linarith [(abs_le.mp h_abs).1]
  linarith

/-- Subadditivity (Finsler triangle inequality): `F_b(u + v) ≤ F_b(u) + F_b(v)`. -/
theorem randersNorm_subadditive {n : ℕ} (b u v : Fin n → ℝ) :
    randersNorm b (fun i => u i + v i) ≤ randersNorm b u + randersNorm b v := by
  unfold randersNorm
  have h_l1 : ∑ i : Fin n, |u i + v i| ≤ (∑ i : Fin n, |u i|) + ∑ i : Fin n, |v i| := by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_le_sum fun i _ => abs_add_le (u i) (v i)
  have h_lin : ∑ i : Fin n, b i * (u i + v i) =
      (∑ i : Fin n, b i * u i) + ∑ i : Fin n, b i * v i := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => by ring
  linarith

end Stratum.Universal.FinslerGeometricAttentionInvariants
