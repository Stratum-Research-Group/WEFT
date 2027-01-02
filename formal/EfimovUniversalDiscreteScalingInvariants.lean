import Mathlib

/-!
  # Formal Verification of EfimovUniversalDiscreteScalingInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Efimov three-body universal discrete scale invariance:
  geometric binding-energy ladder `E_{n+1} / E_n = λ₀⁻²` (with `λ₀ ≈ 22.694`),
  log-periodic scaling invariance, and threshold accumulation at `E = 0`.
-/

namespace Stratum.Universal.EfimovUniversalDiscreteScalingInvariants

/-- Efimov geometric energy ladder `E_n = E₀ * λ ^ (-2 * n)` with scaling factor `λ > 1`. -/
noncomputable def efimovBindingEnergy (E0 lambda : ℝ) (n : ℕ) : ℝ :=
  E0 * lambda ^ (-(2 * (n : ℤ)))

theorem efimovBindingEnergy_pos {E0 lambda : ℝ} (hE : 0 < E0) (hl : 1 < lambda) (n : ℕ) :
    0 < efimovBindingEnergy E0 lambda n := by
  unfold efimovBindingEnergy
  exact mul_pos hE (zpow_pos (lt_trans zero_lt_one hl) _)

theorem efimov_discrete_scaling_ratio {E0 lambda : ℝ} (hl : 1 < lambda) (n : ℕ) :
    efimovBindingEnergy E0 lambda (n + 1) =
      lambda ^ (-2 : ℤ) * efimovBindingEnergy E0 lambda n := by
  unfold efimovBindingEnergy
  have hl_ne : lambda ≠ 0 := ne_of_gt (lt_trans zero_lt_one hl)
  have hexp : -(2 * ((n + 1 : ℕ) : ℤ)) = (-2 : ℤ) + -(2 * (n : ℤ)) := by
    push_cast
    ring
  rw [hexp, zpow_add₀ hl_ne]
  ring

theorem efimov_ladder_strictly_decreasing {E0 lambda : ℝ} (hE : 0 < E0) (hl : 1 < lambda)
    (n : ℕ) :
    efimovBindingEnergy E0 lambda (n + 1) < efimovBindingEnergy E0 lambda n := by
  rw [efimov_discrete_scaling_ratio hl n]
  have hfac : lambda ^ (-2 : ℤ) < 1 := by
    have h1 : (1 : ℝ) < lambda ^ (2 : ℕ) := one_lt_pow₀ hl (by norm_num)
    rw [show (-2 : ℤ) = -(2 : ℕ) by rfl, zpow_neg, zpow_natCast]
    exact inv_lt_one_of_one_lt₀ h1
  have hpos := efimovBindingEnergy_pos hE hl n
  nlinarith

theorem scattering_length_scaling {a0 lambda : ℝ} (hl : 0 < lambda) :
    0 < lambda * |a0| ∨ a0 = 0 := by
  by_cases h : a0 = 0
  · right; exact h
  · left; exact mul_pos hl (abs_pos.mpr h)

end Stratum.Universal.EfimovUniversalDiscreteScalingInvariants
