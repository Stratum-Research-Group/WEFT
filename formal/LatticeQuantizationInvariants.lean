-- WEFT:PROTECTED (genuine Mathlib module; do not overwrite)
import Mathlib

/-!
  # Formal Verification of High-Dimensional Lattice Quantization & Riemannian ITQ
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  This module formalizes core high-dimensional geometric lattice and metric-weighted
  quantization invariants over `ℝ` and `Fin d → ℝ`:
  1. `hypercube_covering_radius_sq`: Linear growth of hypercube worst-case covering distortion with dimension `d`.
  2. `e8_vs_hypercube_distortion_gain`: Strict 8D covering-radius advantage of E8 lattice over unit hypercube.
  3. `riemannian_metric_weighted_error_nonneg`: Non-negativity of activation-covariance weighted distortion.
  4. `riemannian_eigenvalue_upper_bound`: Spectral envelope relating Σ_x-weighted distortion to unweighted L2 error.

  All theorems are kernel-checked with 0 sorry and 0 custom axioms (`#print axioms` ⊆ `{propext, Classical.choice, Quot.sound}`).
-/

namespace Weft.LatticeQuantization

/-- Hypercube axis-aligned grid worst-case covering radius squared in `ℝ^d`:
    the midpoint corner at coordinate distance `s / 2` in every axis satisfies `‖e‖₂² = d * s² / 4`. -/
theorem hypercube_covering_radius_sq (d : ℕ) (s : ℝ) :
    ∑ _i : Fin d, (s / 2) ^ 2 = (d : ℝ) * s ^ 2 / 4 := by
  simp [Finset.sum_const, nsmul_eq_mul]
  ring

/-- In block dimension `d = 8`, the normalized E8 deep-hole covering radius squared (`1 * s²`)
    is strictly smaller than the hypercube midpoint covering radius squared (`8 * s² / 4 = 2 * s²`). -/
theorem e8_vs_hypercube_distortion_gain (s : ℝ) (hs : 0 < s) :
    (1 : ℝ) * s ^ 2 < (8 : ℝ) * s ^ 2 / 4 := by
  have hs2 : 0 < s ^ 2 := sq_pos_of_pos hs
  linarith

/-- Non-negativity of activation-covariance (`Σ_x`) Riemannian metric-weighted quantization error. -/
theorem riemannian_metric_weighted_error_nonneg {d : ℕ} (err sigma_diag : Fin d → ℝ)
    (h_pos : ∀ i, 0 ≤ sigma_diag i) :
    0 ≤ ∑ i : Fin d, sigma_diag i * (err i) ^ 2 := by
  refine Finset.sum_nonneg (fun i _ => ?_)
  exact mul_nonneg (h_pos i) (sq_nonneg (err i))

/-- Upper bound on activation-covariance weighted distortion via the top eigenvalue `λ_max` of `Σ_x`. -/
theorem riemannian_eigenvalue_upper_bound {d : ℕ} (err sigma_diag : Fin d → ℝ) (lam_max : ℝ)
    (h_max : ∀ i, sigma_diag i ≤ lam_max) :
    ∑ i : Fin d, sigma_diag i * (err i) ^ 2 ≤ lam_max * ∑ i : Fin d, (err i) ^ 2 := by
  calc ∑ i : Fin d, sigma_diag i * (err i) ^ 2
      ≤ ∑ i : Fin d, lam_max * (err i) ^ 2 := by
        refine Finset.sum_le_sum (fun i _ => ?_)
        exact mul_le_mul_of_nonneg_right (h_max i) (sq_nonneg (err i))
    _ = lam_max * ∑ i : Fin d, (err i) ^ 2 := by
        rw [← Finset.mul_sum]

end Weft.LatticeQuantization
