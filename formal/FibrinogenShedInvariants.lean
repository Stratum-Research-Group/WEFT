import Mathlib

/-!
  # Formal Verification of FibrinogenShedInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Fibrinogen / fibrin polymerization and plasmin-mediated fibrinolysis:
  exponential clot-lysis decay, Michaelis-Menten plasminogen activation
  saturation, and hemostatic clot-mass conservation bounds.
-/

namespace Stratum.Universal.FibrinogenShedInvariants

/-- Michaelis-Menten plasminogen activation rate `v_max * S / (K_m + S)`. -/
noncomputable def michaelisMentenRate (vMax km S : ℝ) : ℝ :=
  vMax * S / (km + S)

/-- First-order fibrinolytic clot mass `M(t) = M₀ * exp(-k_lysis * t)`. -/
noncomputable def clotMass (M0 kLysis t : ℝ) : ℝ :=
  M0 * Real.exp (-kLysis * t)

theorem michaelisMentenRate_nonneg {vMax km S : ℝ} (hv : 0 ≤ vMax) (hkm : 0 < km) (hS : 0 ≤ S) :
    0 ≤ michaelisMentenRate vMax km S := by
  unfold michaelisMentenRate
  exact div_nonneg (mul_nonneg hv hS) (by linarith)

theorem michaelisMentenRate_lt_vmax {vMax km S : ℝ} (hv : 0 < vMax) (hkm : 0 < km) (hS : 0 ≤ S) :
    michaelisMentenRate vMax km S < vMax := by
  unfold michaelisMentenRate
  have hden : 0 < km + S := by linarith
  rw [div_lt_iff₀ hden]
  nlinarith

theorem clotMass_pos {M0 : ℝ} (hM : 0 < M0) (kLysis t : ℝ) :
    0 < clotMass M0 kLysis t := by
  unfold clotMass
  exact mul_pos hM (Real.exp_pos _)

theorem clotMass_monotone_decay {M0 kLysis t₁ t₂ : ℝ}
    (hM : 0 ≤ M0) (hk : 0 ≤ kLysis) (ht : t₁ ≤ t₂) :
    clotMass M0 kLysis t₂ ≤ clotMass M0 kLysis t₁ := by
  unfold clotMass
  apply mul_le_mul_of_nonneg_left _ hM
  apply Real.exp_le_exp.mpr
  nlinarith

end Stratum.Universal.FibrinogenShedInvariants
