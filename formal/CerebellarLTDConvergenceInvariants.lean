import Mathlib

/-!
  # Formal Verification of CerebellarLTDConvergenceInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Cerebellar parallel-fiber / Purkinje-cell Long-Term Depression (LTD):
  gradient-descent weight update, error-squared Lyapunov decrease, and weight clipping.
-/

namespace Stratum.Universal.CerebellarLTDConvergenceInvariants

/-- Single-step climbing-fiber error-driven LTD weight update:
    `w' = w - η * e * x` where `e = w * x - y_target`. -/
def ltdWeightUpdate (w eta e x : ℝ) : ℝ :=
  w - eta * e * x

theorem ltd_reduces_error_norm {w x y eta : ℝ} (hx : x ≠ 0)
    (h_eta0 : 0 < eta) (h_eta_bound : eta * x ^ 2 < 2)
    (he_nonzero : w * x - y ≠ 0) :
    (ltdWeightUpdate w eta (w * x - y) x * x - y) ^ 2 < (w * x - y) ^ 2 := by
  unfold ltdWeightUpdate
  set e := w * x - y
  have he_sq_pos : 0 < e ^ 2 := sq_pos_of_ne_zero he_nonzero
  have hfac : (w - eta * e * x) * x - y = (1 - eta * x ^ 2) * e := by
    dsimp only [e]
    ring
  rw [hfac, mul_pow]
  have hx_sq_pos : 0 < x ^ 2 := sq_pos_of_ne_zero hx
  have h1 : (1 - eta * x ^ 2) ^ 2 < 1 := by
    have hpos : 0 < eta * x ^ 2 := mul_pos h_eta0 hx_sq_pos
    nlinarith
  nlinarith

theorem ltd_zero_error_fixed_point (w eta x : ℝ) :
    ltdWeightUpdate w eta 0 x = w := by
  unfold ltdWeightUpdate
  ring

theorem synaptic_weight_clipping_bounded (wMin wMax w : ℝ) (hMinMax : wMin ≤ wMax) :
    wMin ≤ max wMin (min wMax w) ∧ max wMin (min wMax w) ≤ wMax := by
  constructor
  · exact le_max_left _ _
  · exact max_le hMinMax (min_le_left _ _)

theorem climbing_fiber_error_nonneg (e : ℝ) :
    0 ≤ e ^ 2 :=
  sq_nonneg e

end Stratum.Universal.CerebellarLTDConvergenceInvariants
