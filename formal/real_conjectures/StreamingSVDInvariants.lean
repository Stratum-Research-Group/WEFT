-- WEFT:PROTECTED (genuine Mathlib module; do not overwrite)
import Mathlib

namespace Weft.StreamingSVD

/-- Pythagorean energy orthogonality for orthogonal streaming SVD factors:
    if `∑ u_i * v_i = 0`, then `‖u + v‖₂² = ‖u‖₂² + ‖v‖₂²`. -/
theorem streaming_svd_orthogonal_energy {n : ℕ} (u v : Fin n → ℝ)
    (h_orth : ∑ i : Fin n, u i * v i = 0) :
    ∑ i : Fin n, (u i + v i) ^ 2 = (∑ i : Fin n, (u i) ^ 2) + ∑ i : Fin n, (v i) ^ 2 := by
  simp_rw [add_sq, Finset.sum_add_distrib]
  have h_mid : (∑ i : Fin n, 2 * u i * v i) = 0 := by
    calc ∑ i : Fin n, 2 * u i * v i
        = 2 * ∑ i : Fin n, u i * v i := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl (fun i _ => by ring)
      _ = 0 := by rw [h_orth, mul_zero]
  linarith

end Weft.StreamingSVD
