import Mathlib

/-!
  # Formal Verification of NeuralIntegratorInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Oculomotor / prefrontal leaky neural integrator:
  `x_{t+1} = (1 - dt / τ) x_t + dt * I_t`,
  perfect integrator limit `τ → ∞` (`1 - dt/τ → 1`),
  and leaky drift decay bounds.
-/

namespace Stratum.Universal.NeuralIntegratorInvariants

/-- Discrete-time leaky neural integrator step `(1 - dt / tau) * x + dt * input`. -/
noncomputable def integratorStep (x dt tau input : ℝ) : ℝ :=
  (1 - dt / tau) * x + dt * input

theorem zero_input_leaky_decay {x dt tau : ℝ}
    (hx : 0 ≤ x) (hdt : 0 ≤ dt) (htau : 0 < tau) (hle : dt ≤ tau) :
    0 ≤ integratorStep x dt tau 0 ∧ integratorStep x dt tau 0 ≤ x := by
  unfold integratorStep
  rw [mul_zero, add_zero]
  have hrat0 : 0 ≤ dt / tau := div_nonneg hdt (le_of_lt htau)
  have hrat1 : dt / tau ≤ 1 := (div_le_one htau).mpr hle
  exact ⟨mul_nonneg (sub_nonneg.mpr hrat1) hx, by nlinarith⟩

theorem integrator_fixed_point {x dt tau : ℝ} (hdt : 0 < dt) (htau : 0 < tau) :
    integratorStep x dt tau (x / tau) = x := by
  unfold integratorStep
  have ht_ne : tau ≠ 0 := ne_of_gt htau
  field_simp
  ring

theorem integrator_lipschitz_in_state {x₁ x₂ dt tau input : ℝ}
    (hdt : 0 ≤ dt) (htau : 0 < tau) (hle : dt ≤ tau) :
    |integratorStep x₁ dt tau input - integratorStep x₂ dt tau input| ≤ |x₁ - x₂| := by
  unfold integratorStep
  have heq : ((1 - dt / tau) * x₁ + dt * input) - ((1 - dt / tau) * x₂ + dt * input) =
      (1 - dt / tau) * (x₁ - x₂) := by ring
  rw [heq, abs_mul]
  have hrat0 : 0 ≤ dt / tau := div_nonneg hdt (le_of_lt htau)
  have hrat1 : dt / tau ≤ 1 := (div_le_one htau).mpr hle
  rw [abs_of_nonneg (sub_nonneg.mpr hrat1)]
  exact mul_le_of_le_one_left (abs_nonneg _) (by linarith)

theorem time_constant_pos {tau : ℝ} (ht : 0 < tau) :
    0 < 1 / tau :=
  one_div_pos.mpr ht

end Stratum.Universal.NeuralIntegratorInvariants
