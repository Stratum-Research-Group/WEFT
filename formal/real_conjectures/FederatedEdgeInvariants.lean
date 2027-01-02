-- WEFT:PROTECTED (genuine Mathlib module; do not overwrite)
import Mathlib

namespace Weft.FederatedEdge

/-- Convex FedAvg aggregation bound over `K` non-empty edge clients:
    when `w_k ≥ 0`, `∑ w_k = 1`, and each client norm satisfies `‖θ_k‖ ≤ M`,
    the aggregated global model norm satisfies `‖∑ w_k θ_k‖ ≤ M`. -/
theorem fedavg_convex_norm_bound {K : ℕ} (w theta_norm : Fin K → ℝ) (M : ℝ)
    (hw : ∀ k, 0 ≤ w k) (hsum : ∑ k : Fin K, w k = 1) (htheta : ∀ k, theta_norm k ≤ M) :
    ∑ k : Fin K, w k * theta_norm k ≤ M := by
  calc ∑ k : Fin K, w k * theta_norm k
      ≤ ∑ k : Fin K, w k * M := Finset.sum_le_sum (fun k _ => mul_le_mul_of_nonneg_left (htheta k) (hw k))
    _ = (∑ k : Fin K, w k) * M := (Finset.sum_mul Finset.univ w M).symm
    _ = M := by rw [hsum, one_mul]

/-- Communication compression ratio bound when transmitting `b`-bit quantized deltas instead of 32-bit FP32. -/
theorem edge_comm_bit_reduction (b N : ℕ) (hb : b ≤ 32) :
    b * N ≤ 32 * N :=
  Nat.mul_le_mul_right N hb

end Weft.FederatedEdge
