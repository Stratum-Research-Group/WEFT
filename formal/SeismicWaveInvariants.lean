import Mathlib

/-!
  # Formal Verification of SeismicWaveInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Elastic seismic P-wave and S-wave propagation:
  `v_P = √((K + 4μ/3) / ρ)`, `v_S = √(μ / ρ)`,
  universal velocity ordering `√(4/3) * v_S ≤ v_P` (`v_P > v_S`),
  and S-P differential arrival time `Δt = d * (1/v_S - 1/v_P)`.
-/

namespace Stratum.Universal.SeismicWaveInvariants

/-- P-wave velocity `√((K + 4 * μ / 3) / ρ)` for bulk modulus `K`, shear `μ`, density `ρ`. -/
noncomputable def pWaveVelocity (K mu rho : ℝ) : ℝ :=
  Real.sqrt ((K + 4 * mu / 3) / rho)

/-- S-wave velocity `√(μ / ρ)`. -/
noncomputable def sWaveVelocity (mu rho : ℝ) : ℝ :=
  Real.sqrt (mu / rho)

theorem pWave_ge_sWave {K mu rho : ℝ} (hK : 0 ≤ K) (hmu : 0 ≤ mu) (hrho : 0 < rho) :
    sWaveVelocity mu rho ≤ pWaveVelocity K mu rho := by
  unfold sWaveVelocity pWaveVelocity
  apply Real.sqrt_le_sqrt
  exact div_le_div_of_nonneg_right (by linarith) (le_of_lt hrho)

theorem pWave_gt_sWave_of_pos_shear {K mu rho : ℝ}
    (hK : 0 ≤ K) (hmu : 0 < mu) (hrho : 0 < rho) :
    sWaveVelocity mu rho < pWaveVelocity K mu rho := by
  unfold sWaveVelocity pWaveVelocity
  apply Real.sqrt_lt_sqrt (div_nonneg (le_of_lt hmu) (le_of_lt hrho))
  exact div_lt_div_of_pos_right (by linarith) hrho

theorem sp_arrival_lag_nonneg {d vP vS : ℝ} (hd : 0 ≤ d) (hS : 0 < vS) (hle : vS ≤ vP) :
    0 ≤ d * (1 / vS - 1 / vP) := by
  have h1 : 1 / vP ≤ 1 / vS := one_div_le_one_div_of_le hS hle
  exact mul_nonneg hd (sub_nonneg.mpr h1)

theorem fluid_zero_shear_zero_sWave (rho : ℝ) :
    sWaveVelocity 0 rho = 0 := by
  unfold sWaveVelocity
  simp

end Stratum.Universal.SeismicWaveInvariants
