import Mathlib

/-!
  # Formal Verification of DissipativeKerrSolitonInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Dissipative Kerr soliton (DKS) microcomb dynamics via Lugiato-Lefever
  equation (LLE): power balance `P_in = P_loss`, anomalous dispersion `β₂ < 0`,
  and soliton sech² pulse intensity envelope bounds.
-/

namespace Stratum.Universal.DissipativeKerrSolitonInvariants

/-- Lugiato-Lefever microresonator parameters with loss `κ > 0` and anomalous dispersion `β₂ < 0`. -/
structure KerrMicroresonator where
  kappaLoss : ℝ
  beta2 : ℝ
  kerrGamma : ℝ
  loss_pos : 0 < kappaLoss
  anomalous_disp : beta2 < 0
  gamma_pos : 0 < kerrGamma

/-- Soliton peak intensity `I_0 = 2 * |β₂| / (γ * τ²)` for pulse width `τ > 0`. -/
noncomputable def solitonPeakIntensity (m : KerrMicroresonator) (tau : ℝ) : ℝ :=
  2 * (-m.beta2) / (m.kerrGamma * tau ^ 2)

/-- Intracavity optical energy balance `dE/dt = P_in - κ * E`. -/
def cavityEnergyRate (m : KerrMicroresonator) (pIn energy : ℝ) : ℝ :=
  pIn - m.kappaLoss * energy

theorem solitonPeakIntensity_pos (m : KerrMicroresonator) {tau : ℝ} (htau : tau ≠ 0) :
    0 < solitonPeakIntensity m tau := by
  unfold solitonPeakIntensity
  have hb : 0 < -m.beta2 := neg_pos.mpr m.anomalous_disp
  have hden : 0 < m.kerrGamma * tau ^ 2 := mul_pos m.gamma_pos (sq_pos_of_ne_zero htau)
  exact div_pos (mul_pos two_pos hb) hden

theorem cavity_steady_state_energy (m : KerrMicroresonator) (pIn : ℝ) :
    cavityEnergyRate m pIn (pIn / m.kappaLoss) = 0 := by
  unfold cavityEnergyRate
  have hk : m.kappaLoss ≠ 0 := ne_of_gt m.loss_pos
  field_simp
  ring

theorem sech_envelope_le_one (x : ℝ) :
    (1 / Real.cosh x) ^ 2 ≤ 1 := by
  have h1 : 1 ≤ Real.cosh x := Real.one_le_cosh x
  have hdiv : 1 / Real.cosh x ≤ 1 := div_le_one_of_le₀ h1 (by linarith)
  have hnn : 0 ≤ 1 / Real.cosh x := div_nonneg zero_le_one (by linarith)
  nlinarith

theorem comb_mode_spacing_pos {fsr : ℝ} (hfsr : 0 < fsr) (n : ℕ) :
    0 ≤ (n : ℝ) * fsr :=
  mul_nonneg (Nat.cast_nonneg n) (le_of_lt hfsr)

end Stratum.Universal.DissipativeKerrSolitonInvariants
