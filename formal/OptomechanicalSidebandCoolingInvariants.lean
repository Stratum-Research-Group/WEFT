import Mathlib

/-!
  # Formal Verification of OptomechanicalSidebandCoolingInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Cavity optomechanical resolved-sideband cooling:
  sideband resolution `κ < ω_m`, red-sideband cooling rate `Γ_opt = 4 g² / κ`,
  and quantum ground-state occupancy `n_min ≈ (κ / (4 ω_m))² < 1`.
-/

namespace Stratum.Universal.OptomechanicalSidebandCoolingInvariants

/-- Resolved-sideband minimum phonon occupancy `n_min = (κ / (4 * ω_m))²`. -/
noncomputable def sidebandMinPhonons (kappa omegaM : ℝ) : ℝ :=
  (kappa / (4 * omegaM)) ^ 2

/-- Optomechanical cooling rate `Γ_opt = 4 * g² / κ` on the red sideband. -/
noncomputable def optomechanicalCoolingRate (g kappa : ℝ) : ℝ :=
  4 * g ^ 2 / kappa

theorem sidebandMinPhonons_nonneg (kappa omegaM : ℝ) :
    0 ≤ sidebandMinPhonons kappa omegaM :=
  sq_nonneg _

theorem resolved_sideband_sub_one_phonon {kappa omegaM : ℝ}
    (hk : 0 ≤ kappa) (hw : 0 < omegaM) (hres : kappa < 4 * omegaM) :
    sidebandMinPhonons kappa omegaM < 1 := by
  unfold sidebandMinPhonons
  have hrat0 : 0 ≤ kappa / (4 * omegaM) := div_nonneg hk (by linarith)
  have hrat1 : kappa / (4 * omegaM) < 1 := (div_lt_one (by linarith)).mpr hres
  nlinarith

theorem optomechanicalCoolingRate_pos {g kappa : ℝ} (hg : g ≠ 0) (hk : 0 < kappa) :
    0 < optomechanicalCoolingRate g kappa := by
  unfold optomechanicalCoolingRate
  exact div_pos (mul_pos (by norm_num) (sq_pos_of_ne_zero hg)) hk

theorem cooperativity_pos {g kappa gammaM : ℝ} (hg : g ≠ 0) (hk : 0 < kappa) (hm : 0 < gammaM) :
    0 < 4 * g ^ 2 / (kappa * gammaM) := by
  exact div_pos (mul_pos (by norm_num) (sq_pos_of_ne_zero hg)) (mul_pos hk hm)

end Stratum.Universal.OptomechanicalSidebandCoolingInvariants
