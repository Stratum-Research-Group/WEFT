-- WEFT:PROTECTED (genuine Mathlib module; do not overwrite)
import Mathlib

namespace Weft.CyclicGym

/-- Geometric decay across `T` cyclic curriculum episodes with contraction factor `ρ ∈ [0, 1]`. -/
theorem cyclic_curriculum_contraction (L0 ρ : ℝ) (hL : 0 ≤ L0) (hρ0 : 0 ≤ ρ) (hρ1 : ρ ≤ 1) (T : ℕ) :
    L0 * ρ ^ T ≤ L0 := by
  have h_pow : ρ ^ T ≤ 1 := pow_le_one₀ hρ0 hρ1
  nlinarith

/-- Cosine annealing cyclic schedule stays strictly inside `[eta_min, eta_max]`. -/
theorem cyclic_cosine_lr_bounds (eta_min eta_max cos_val : ℝ)
    (hle : eta_min ≤ eta_max) (hc1 : -1 ≤ cos_val) (hc2 : cos_val ≤ 1) :
    eta_min ≤ eta_min + (eta_max - eta_min) * (1 + cos_val) / 2 ∧
      eta_min + (eta_max - eta_min) * (1 + cos_val) / 2 ≤ eta_max := by
  have hd : 0 ≤ eta_max - eta_min := sub_nonneg.mpr hle
  have ht0 : 0 ≤ (1 + cos_val) / 2 := by linarith
  have ht1 : (1 + cos_val) / 2 ≤ 1 := by linarith
  constructor
  · nlinarith [mul_nonneg hd ht0]
  · nlinarith [mul_le_mul_of_nonneg_left ht1 hd]

end Weft.CyclicGym
