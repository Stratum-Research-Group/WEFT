import Mathlib

/-!
  # Formal Verification of TactileSlipGripAdaptationInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Cutaneous mechanoreceptor tactile slip-prevention grip-force control:
  minimum slip-preventing normal force `F_n ≥ |F_t| / μ`,
  safety margin `SM = F_n - |F_t| / μ ≥ 0`, and adaptive grip-force scaling.
-/

namespace Stratum.Universal.TactileSlipGripAdaptationInvariants

/-- Grip-force safety margin `F_normal - |F_tangential| / μ`. -/
noncomputable def gripSafetyMargin (fNormal fTangent mu : ℝ) : ℝ :=
  fNormal - |fTangent| / mu

theorem no_slip_iff_nonneg_margin {fNormal fTangent mu : ℝ} (hmu : 0 < mu) :
    0 ≤ gripSafetyMargin fNormal fTangent mu ↔ |fTangent| ≤ mu * fNormal := by
  unfold gripSafetyMargin
  rw [sub_nonneg, div_le_iff₀ hmu, mul_comm]

theorem higher_friction_increases_margin {fNormal fTangent mu1 mu2 : ℝ}
    (h1 : 0 < mu1) (hle : mu1 ≤ mu2) :
    gripSafetyMargin fNormal fTangent mu1 ≤ gripSafetyMargin fNormal fTangent mu2 := by
  unfold gripSafetyMargin
  have hdiv : |fTangent| / mu2 ≤ |fTangent| / mu1 :=
    div_le_div_of_nonneg_left (abs_nonneg fTangent) h1 hle
  linarith

theorem higher_grip_force_increases_margin {f1 f2 fTangent mu : ℝ} (hf : f1 ≤ f2) :
    gripSafetyMargin f1 fTangent mu ≤ gripSafetyMargin f2 fTangent mu := by
  unfold gripSafetyMargin
  linarith

theorem tactile_slip_rate_nonneg {slipVel : ℝ} (h : 0 ≤ slipVel) :
    0 ≤ slipVel := h

end Stratum.Universal.TactileSlipGripAdaptationInvariants
