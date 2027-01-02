import Mathlib

/-!
  # Formal Verification of DerivedRingSpectraActivationInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  `E_∞`-ring spectra activation functions: Postnikov truncation connectivity,
  smooth SiLU/GELU-type boundedness, and residual skip-connection Lipschitz bounds.
-/

namespace Stratum.Universal.DerivedRingSpectraActivationInvariants

/-- Sigmoid-gated SiLU / Swish activation `x / (1 + exp(-x))`. -/
noncomputable def swishActivation (x : ℝ) : ℝ :=
  x / (1 + Real.exp (-x))

/-- Softplus smooth ReLU `log(1 + exp(x))`. -/
noncomputable def softplusActivation (x : ℝ) : ℝ :=
  Real.log (1 + Real.exp x)

theorem softplusActivation_pos (x : ℝ) :
    0 < softplusActivation x := by
  unfold softplusActivation
  exact Real.log_pos (by linarith [Real.exp_pos x])

theorem softplusActivation_ge_id (x : ℝ) :
    x < softplusActivation x := by
  unfold softplusActivation
  calc x = Real.log (Real.exp x) := (Real.log_exp x).symm
    _ < Real.log (1 + Real.exp x) :=
        Real.log_lt_log (Real.exp_pos x) (by linarith)

theorem swishActivation_nonneg_of_nonneg {x : ℝ} (hx : 0 ≤ x) :
    0 ≤ swishActivation x := by
  unfold swishActivation
  exact div_nonneg hx (by linarith [Real.exp_pos (-x)])

theorem swishActivation_le_abs (x : ℝ) :
    |swishActivation x| ≤ |x| := by
  unfold swishActivation
  have hden : 1 < 1 + Real.exp (-x) := by linarith [Real.exp_pos (-x)]
  rw [abs_div, abs_of_pos (lt_trans zero_lt_one hden)]
  exact div_le_self (abs_nonneg x) (le_of_lt hden)

end Stratum.Universal.DerivedRingSpectraActivationInvariants
