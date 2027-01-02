import Mathlib

/-!
  # Formal Verification of BoseHubbardMottTransitionInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Bose-Hubbard atomic-limit Mott insulator ground-state energies,
  particle/hole excitation gaps `Δ_+ + Δ_- = U`, and Mott lobe stability.
-/

namespace Stratum.Universal.BoseHubbardMottTransitionInvariants

/-- On-site Bose-Hubbard energy `E(n) = (U / 2) * n * (n - 1) - μ * n`. -/
noncomputable def atomicEnergy (U mu : ℝ) (n : ℕ) : ℝ :=
  (U / 2) * (n : ℝ) * ((n : ℝ) - 1) - mu * (n : ℝ)

/-- Particle addition gap `Δ_+(n) = E(n+1) - E(n) = U * n - μ`. -/
def particleGap (U mu : ℝ) (n : ℕ) : ℝ :=
  U * (n : ℝ) - mu

/-- Hole removal gap `Δ_-(n) = E(n-1) - E(n) = μ - U * (n - 1)` for `n ≥ 1`. -/
def holeGap (U mu : ℝ) (n : ℕ) : ℝ :=
  mu - U * ((n : ℝ) - 1)

theorem particleGap_eq_energy_diff (U mu : ℝ) (n : ℕ) :
    atomicEnergy U mu (n + 1) - atomicEnergy U mu n = particleGap U mu n := by
  unfold atomicEnergy particleGap
  push_cast
  ring

theorem mott_gap_sum_eq_U (U mu : ℝ) (n : ℕ) :
    particleGap U mu n + holeGap U mu n = U := by
  unfold particleGap holeGap
  ring

theorem mott_lobe_stability {U mu : ℝ} {n : ℕ}
    (h_lower : U * ((n : ℝ) - 1) < mu) (h_upper : mu < U * (n : ℝ)) :
    0 < particleGap U mu n ∧ 0 < holeGap U mu n := by
  unfold particleGap holeGap
  exact ⟨sub_pos.mpr h_upper, sub_pos.mpr h_lower⟩

theorem superfluid_hopping_reduces_gap {U t z : ℝ} (ht : 0 ≤ t) (hz : 0 ≤ z) :
    U - 2 * z * t ≤ U := by
  nlinarith

end Stratum.Universal.BoseHubbardMottTransitionInvariants
