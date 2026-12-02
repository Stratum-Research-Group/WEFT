-- WEFT:PROTECTED (genuine Mathlib module; do not overwrite)
import Mathlib

namespace Weft.GrandSynthesis

/-- Two-stage Lipschitz residual composition error telescope bound:
    if `f₂` is `L₂`-Lipschitz and single-step errors satisfy `|f₁_hat - f₁| ≤ ε₁` and `|f₂_hat - f₂| ≤ ε₂`,
    total composed deviation satisfies `|f₂_hat(f₁_hat) - f₂(f₁)| ≤ ε₂ + L₂ * ε₁`. -/
theorem two_layer_error_telescope (y₁ y₁_hat y₂_on_hat y₂_on_true y₂_hat_on_hat L₂ ε₁ ε₂ : ℝ)
    (hL : 0 ≤ L₂)
    (h1 : |y₁_hat - y₁| ≤ ε₁)
    (h2_lip : |y₂_on_hat - y₂_on_true| ≤ L₂ * |y₁_hat - y₁|)
    (h2_approx : |y₂_hat_on_hat - y₂_on_hat| ≤ ε₂) :
    |y₂_hat_on_hat - y₂_on_true| ≤ ε₂ + L₂ * ε₁ := by
  have h_tri : |y₂_hat_on_hat - y₂_on_true| ≤
      |y₂_hat_on_hat - y₂_on_hat| + |y₂_on_hat - y₂_on_true| := by
    have h_eq : y₂_hat_on_hat - y₂_on_true =
        (y₂_hat_on_hat - y₂_on_hat) + (y₂_on_hat - y₂_on_true) := by ring
    rw [h_eq]
    exact abs_add_le _ _
  have h_mul : L₂ * |y₁_hat - y₁| ≤ L₂ * ε₁ := mul_le_mul_of_nonneg_left h1 hL
  linarith

end Weft.GrandSynthesis
