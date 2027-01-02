import Mathlib

/-!
  # Formal Verification of HighHarmonicCutoffInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  High-harmonic generation (HHG) three-step model:
  ponderomotive energy `U_p = E₀² / (4 ω²)`, Lewenstein cutoff law
  `ℏ ω_max = I_p + 3.17 * U_p`, and quadratic laser-intensity scaling.
-/

namespace Stratum.Universal.HighHarmonicCutoffInvariants

/-- Ponderomotive quiver energy `U_p = E₀² / (4 * ω²)`. -/
noncomputable def ponderomotiveEnergy (E0 omega : ℝ) : ℝ :=
  E0 ^ 2 / (4 * omega ^ 2)

/-- High-harmonic cutoff photon energy `E_max = I_p + (317 / 100) * U_p`. -/
noncomputable def hhgCutoffEnergy (Ip Up : ℝ) : ℝ :=
  Ip + (317 / 100 : ℝ) * Up

theorem ponderomotiveEnergy_nonneg (E0 omega : ℝ) :
    0 ≤ ponderomotiveEnergy E0 omega := by
  unfold ponderomotiveEnergy
  positivity

theorem hhgCutoffEnergy_gt_ionization {Ip Up : ℝ} (hIp : 0 < Ip) (hUp : 0 < Up) :
    Ip < hhgCutoffEnergy Ip Up := by
  unfold hhgCutoffEnergy
  linarith

theorem ponderomotiveEnergy_quad_field {c E0 omega : ℝ} :
    ponderomotiveEnergy (c * E0) omega = c ^ 2 * ponderomotiveEnergy E0 omega := by
  unfold ponderomotiveEnergy
  ring

theorem cutoff_harmonic_order_pos {Emax omega : ℝ} (hE : 0 < Emax) (ho : 0 < omega) :
    0 < Emax / omega :=
  div_pos hE ho

end Stratum.Universal.HighHarmonicCutoffInvariants
