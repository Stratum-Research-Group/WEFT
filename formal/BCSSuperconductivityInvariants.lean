import Mathlib

/-!
  # Formal Verification of BCSSuperconductivityInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  BCS quasiparticle dispersion E_k = √(ξ_k² + Δ²), spectral gap lower bound,
  and weak-coupling superconducting gap Δ = 2 ω_D exp(-1 / (N₀ V)).
-/

namespace Stratum.Universal.BCSSuperconductivityInvariants

/-- BCS superconductor parameters with Debye cutoff `ω_D > 0`, DOS `N₀ > 0`,
    and attractive pairing potential `V > 0`. -/
structure BCSParameters where
  omegaD : ℝ
  dosN0 : ℝ
  couplingV : ℝ
  omegaD_pos : 0 < omegaD
  dosN0_pos : 0 < dosN0
  couplingV_pos : 0 < couplingV

/-- Bogoliubov quasiparticle dispersion `E_k = √(ξ² + Δ²)`. -/
noncomputable def quasiparticleEnergy (xi delta : ℝ) : ℝ :=
  Real.sqrt (xi ^ 2 + delta ^ 2)

/-- Weak-coupling BCS gap `Δ = 2 * ω_D * exp(-1 / (N₀ * V))`. -/
noncomputable def weakCouplingGap (p : BCSParameters) : ℝ :=
  2 * p.omegaD * Real.exp (-1 / (p.dosN0 * p.couplingV))

theorem quasiparticleEnergy_ge_gap (xi : ℝ) {delta : ℝ} (hd : 0 ≤ delta) :
    delta ≤ quasiparticleEnergy xi delta := by
  unfold quasiparticleEnergy
  have hsq : delta ^ 2 ≤ xi ^ 2 + delta ^ 2 := le_add_of_nonneg_left (sq_nonneg xi)
  calc delta = Real.sqrt (delta ^ 2) := (Real.sqrt_sq hd).symm
    _ ≤ Real.sqrt (xi ^ 2 + delta ^ 2) := Real.sqrt_le_sqrt hsq

theorem quasiparticleEnergy_ge_abs_xi (xi delta : ℝ) :
    |xi| ≤ quasiparticleEnergy xi delta := by
  unfold quasiparticleEnergy
  have hsq : xi ^ 2 ≤ xi ^ 2 + delta ^ 2 := le_add_of_nonneg_right (sq_nonneg delta)
  calc |xi| = Real.sqrt (xi ^ 2) := (Real.sqrt_sq_eq_abs xi).symm
    _ ≤ Real.sqrt (xi ^ 2 + delta ^ 2) := Real.sqrt_le_sqrt hsq

theorem weakCouplingGap_pos (p : BCSParameters) :
    0 < weakCouplingGap p := by
  unfold weakCouplingGap
  exact mul_pos (mul_pos two_pos p.omegaD_pos) (Real.exp_pos _)

theorem weakCouplingGap_lt_cutoff (p : BCSParameters) :
    weakCouplingGap p < 2 * p.omegaD := by
  unfold weakCouplingGap
  have hexp_lt : Real.exp (-1 / (p.dosN0 * p.couplingV)) < 1 := by
    rw [Real.exp_lt_one_iff]
    exact div_neg_of_neg_of_pos (by norm_num) (mul_pos p.dosN0_pos p.couplingV_pos)
  nlinarith [p.omegaD_pos]

end Stratum.Universal.BCSSuperconductivityInvariants
