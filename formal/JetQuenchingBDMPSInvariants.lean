import Mathlib

/-!
  # Formal Verification of JetQuenchingBDMPSInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  BDMPS-Z parton energy loss in quark-gluon plasma (QGP):
  radiative energy loss `ΔE = α_s N_c q̂ L² / 4`, nuclear modification
  factor `R_AA ∈ (0, 1]`, and quadratic path-length `L²` scaling.
-/

namespace Stratum.Universal.JetQuenchingBDMPSInvariants

/-- BDMPS radiative parton energy loss `ΔE = (1 / 4) * α_s * N_c * q̂ * L²`. -/
noncomputable def bdmpsEnergyLoss (alphaS nc qhat L : ℝ) : ℝ :=
  (1 / 4 : ℝ) * alphaS * nc * qhat * L ^ 2

/-- Nuclear modification factor suppression `R_AA = exp(-κ * ΔE)`. -/
noncomputable def nuclearModificationRAA (kappa deltaE : ℝ) : ℝ :=
  Real.exp (-kappa * deltaE)

theorem bdmpsEnergyLoss_nonneg {alphaS nc qhat : ℝ}
    (ha : 0 ≤ alphaS) (hn : 0 ≤ nc) (hq : 0 ≤ qhat) (L : ℝ) :
    0 ≤ bdmpsEnergyLoss alphaS nc qhat L := by
  unfold bdmpsEnergyLoss
  positivity

theorem bdmpsEnergyLoss_quadratic_length {alphaS nc qhat c L : ℝ} :
    bdmpsEnergyLoss alphaS nc qhat (c * L) = c ^ 2 * bdmpsEnergyLoss alphaS nc qhat L := by
  unfold bdmpsEnergyLoss
  ring

theorem nuclearModificationRAA_pos (kappa deltaE : ℝ) :
    0 < nuclearModificationRAA kappa deltaE :=
  Real.exp_pos _

theorem nuclearModificationRAA_le_one {kappa deltaE : ℝ} (hk : 0 ≤ kappa) (hd : 0 ≤ deltaE) :
    nuclearModificationRAA kappa deltaE ≤ 1 := by
  unfold nuclearModificationRAA
  rw [Real.exp_le_one_iff]
  nlinarith

end Stratum.Universal.JetQuenchingBDMPSInvariants
