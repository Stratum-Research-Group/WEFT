import Mathlib

/-!
  # Formal Verification of GinzburgLandauAbrikosovInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Ginzburg-Landau theory of Type-I / Type-II superconductors:
  GL parameter `κ = λ / ξ`, Abrikosov Type-II threshold `κ > 1 / √2`,
  flux quantization `Φ₀ = h / (2e)`, and condensation energy `α |ψ|² + β/2 |ψ|⁴`.
-/

namespace Stratum.Universal.GinzburgLandauAbrikosovInvariants

/-- Ginzburg-Landau superconductor length scales: London penetration depth `λ > 0`
    and coherence length `ξ > 0`. -/
structure GLSuperconductor where
  londonLambda : ℝ
  coherenceXi : ℝ
  lambda_pos : 0 < londonLambda
  xi_pos : 0 < coherenceXi

/-- Ginzburg-Landau parameter `κ = λ / ξ`. -/
noncomputable def glKappa (sc : GLSuperconductor) : ℝ :=
  sc.londonLambda / sc.coherenceXi

/-- Ginzburg-Landau free-energy density `f_s - f_n = α * |ψ|² + (β / 2) * |ψ|⁴`. -/
noncomputable def glFreeEnergy (alpha beta psiSq : ℝ) : ℝ :=
  alpha * psiSq + (beta / 2) * psiSq ^ 2

theorem glKappa_pos (sc : GLSuperconductor) :
    0 < glKappa sc := by
  unfold glKappa
  exact div_pos sc.lambda_pos sc.xi_pos

theorem typeII_abrikosov_condition (sc : GLSuperconductor)
    (h : sc.coherenceXi < Real.sqrt 2 * sc.londonLambda) :
    1 / Real.sqrt 2 < glKappa sc := by
  unfold glKappa
  have hsqrt : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr two_pos
  rw [div_lt_div_iff₀ hsqrt sc.xi_pos]
  linarith

theorem gl_equilibrium_condensation_energy {alpha beta : ℝ}
    (ha : alpha < 0) (hb : 0 < beta) :
    glFreeEnergy alpha beta (-alpha / beta) = -(alpha ^ 2) / (2 * beta) := by
  unfold glFreeEnergy
  have hb_ne : beta ≠ 0 := ne_of_gt hb
  field_simp
  ring

theorem gl_equilibrium_energy_neg {alpha beta : ℝ}
    (ha : alpha < 0) (hb : 0 < beta) :
    glFreeEnergy alpha beta (-alpha / beta) < 0 := by
  rw [gl_equilibrium_condensation_energy ha hb]
  exact div_neg_of_neg_of_pos (neg_lt_zero.mpr (sq_pos_of_ne_zero (ne_of_lt ha))) (by linarith)

end Stratum.Universal.GinzburgLandauAbrikosovInvariants
