import Mathlib

/-!
  # Formal Verification of BogoliubovRotonLandauInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Bogoliubov quasiparticle dispersion `E(p) = √(ε_p (ε_p + 2gn))`,
  speed of sound, and Landau superfluid critical velocity criterion.
-/

namespace Stratum.Universal.BogoliubovRotonLandauInvariants

/-- Bogoliubov excitation energy `E(p) = √(ε * (ε + 2 * g * n))`. -/
noncomputable def bogoliubovEnergy (eps g n : ℝ) : ℝ :=
  Real.sqrt (eps * (eps + 2 * g * n))

theorem bogoliubovEnergy_ge_free {eps g n : ℝ} (heps : 0 ≤ eps) (hg : 0 ≤ g) (hn : 0 ≤ n) :
    eps ≤ bogoliubovEnergy eps g n := by
  unfold bogoliubovEnergy
  have hle : eps ^ 2 ≤ eps * (eps + 2 * g * n) := by
    have h2 : 0 ≤ 2 * g * n := by positivity
    nlinarith
  calc eps = Real.sqrt (eps ^ 2) := (Real.sqrt_sq heps).symm
    _ ≤ Real.sqrt (eps * (eps + 2 * g * n)) := Real.sqrt_le_sqrt hle

theorem landau_no_dissipation {E p v : ℝ} (hp : 0 < p) (hcrit : v < E / p) :
    E - p * v > 0 := by
  have h1 : v * p < E := (lt_div_iff₀ hp).mp hcrit
  linarith

theorem roton_gap_positive_critical_velocity {delta p₀ : ℝ} (hd : 0 < delta) (hp : 0 < p₀) :
    0 < delta / p₀ :=
  div_pos hd hp

theorem bogoliubov_phonon_monotone {eps₁ eps₂ g n : ℝ}
    (he1 : 0 ≤ eps₁) (hle : eps₁ ≤ eps₂) (hg : 0 ≤ g) (hn : 0 ≤ n) :
    bogoliubovEnergy eps₁ g n ≤ bogoliubovEnergy eps₂ g n := by
  unfold bogoliubovEnergy
  apply Real.sqrt_le_sqrt
  have hgn : 0 ≤ 2 * g * n := by positivity
  nlinarith

end Stratum.Universal.BogoliubovRotonLandauInvariants
