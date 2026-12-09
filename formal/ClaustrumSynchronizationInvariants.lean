import Mathlib

/-!
  # Formal Verification of ClaustrumSynchronizationInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Kuramoto-style claustrocortical phase synchronization, order parameter
  magnitude `R ∈ [0, 1]`, and phase-locking coupling bounds.
-/

namespace Stratum.Universal.ClaustrumSynchronizationInvariants

/-- Kuramoto phase-coupling mismatch decay `d(Δθ)/dt = Δω - K * sin(Δθ)`. -/
noncomputable def phaseDrift (deltaOmega K deltaTheta : ℝ) : ℝ :=
  deltaOmega - K * Real.sin deltaTheta

/-- Mean-field coherence cosine sum `R_cos = (1 / N) * ∑_{i ∈ S} cos(θ_i - ψ)`. -/
noncomputable def meanCosineCoherence {ι : Type*} (S : Finset ι) (theta : ι → ℝ) (psi : ℝ) : ℝ :=
  (∑ i ∈ S, Real.cos (theta i - psi)) / (S.card : ℝ)

theorem perfect_synchrony_coherence_one {ι : Type*} (S : Finset ι) (hS : S.Nonempty) (psi : ℝ) :
    meanCosineCoherence S (fun _ => psi) psi = 1 := by
  unfold meanCosineCoherence
  have hsum : ∑ _i ∈ S, Real.cos (psi - psi) = (S.card : ℝ) := by
    simp
  rw [hsum]
  have hcard : (S.card : ℝ) ≠ 0 := by exact_mod_cast Finset.Nonempty.card_ne_zero hS
  exact div_self hcard

theorem meanCosineCoherence_abs_le_one {ι : Type*} (S : Finset ι) (hS : S.Nonempty)
    (theta : ι → ℝ) (psi : ℝ) :
    |meanCosineCoherence S theta psi| ≤ 1 := by
  unfold meanCosineCoherence
  have hcard_pos : (0 : ℝ) < S.card := by exact_mod_cast Finset.Nonempty.card_pos hS
  rw [abs_div, abs_of_pos hcard_pos, div_le_one hcard_pos]
  calc |∑ i ∈ S, Real.cos (theta i - psi)|
      ≤ ∑ i ∈ S, |Real.cos (theta i - psi)| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i ∈ S, (1 : ℝ) :=
        Finset.sum_le_sum (fun i _ => Real.abs_cos_le_one _)
    _ = (S.card : ℝ) := by simp

theorem phaseLocking_condition_bounds_detuning {K deltaOmega deltaTheta : ℝ}
    (hK : 0 ≤ K) (hlock : phaseDrift deltaOmega K deltaTheta = 0) :
    |deltaOmega| ≤ K := by
  unfold phaseDrift at hlock
  have heq : deltaOmega = K * Real.sin deltaTheta := sub_eq_zero.mp hlock
  rw [heq, abs_mul, abs_of_nonneg hK]
  exact mul_le_of_le_one_right hK (Real.abs_sin_le_one deltaTheta)

theorem zero_detuning_zero_phase_is_equilibrium (K : ℝ) :
    phaseDrift 0 K 0 = 0 := by
  unfold phaseDrift
  simp

end Stratum.Universal.ClaustrumSynchronizationInvariants
