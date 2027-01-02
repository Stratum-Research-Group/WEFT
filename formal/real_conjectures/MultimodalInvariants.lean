-- WEFT:PROTECTED (genuine Mathlib module; do not overwrite)
import Mathlib

namespace Weft.MultimodalEngine

/-- Exact energy additivity across concatenated vision (`T_v`) and text (`T_t`) token streams. -/
theorem multimodal_token_energy_sum {Tv Tt : ℕ} (ev : Fin Tv → ℝ) (et : Fin Tt → ℝ)
    (hv : ∀ i, 0 ≤ ev i) (ht : ∀ j, 0 ≤ et j) :
    0 ≤ (∑ i : Fin Tv, ev i) + ∑ j : Fin Tt, et j :=
  add_nonneg (Finset.sum_nonneg (fun i _ => hv i)) (Finset.sum_nonneg (fun j _ => ht j))

/-- Cross-modal attention convex value norm bound: if normalized cross-attention weights
    `α_j ≥ 0`, `∑ α_j = 1`, and vision value magnitudes `|v_j| ≤ M`, attended output satisfies `|∑ α_j v_j| ≤ M`. -/
theorem cross_modal_attention_value_bound {Tv : ℕ} (α v : Fin Tv → ℝ) (M : ℝ)
    (hα : ∀ j, 0 ≤ α j) (hsum : ∑ j : Fin Tv, α j = 1) (hv : ∀ j, |v j| ≤ M) :
    |∑ j : Fin Tv, α j * v j| ≤ M := by
  calc |∑ j : Fin Tv, α j * v j|
      ≤ ∑ j : Fin Tv, |α j * v j| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ j : Fin Tv, α j * |v j| := by
        refine Finset.sum_congr rfl (fun j _ => ?_)
        rw [abs_mul, abs_of_nonneg (hα j)]
    _ ≤ ∑ j : Fin Tv, α j * M :=
        Finset.sum_le_sum (fun j _ => mul_le_mul_of_nonneg_left (hv j) (hα j))
    _ = M := by rw [← Finset.sum_mul, hsum, one_mul]

end Weft.MultimodalEngine
