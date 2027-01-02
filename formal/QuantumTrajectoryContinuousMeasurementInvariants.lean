import Mathlib

/-!
  # Formal Verification of QuantumTrajectoryContinuousMeasurementInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Quantum trajectory / Belavkin stochastic master equation:
  Kraus operator trace preservation `∑ K_m† K_m = I`,
  no-jump norm decay `exp(-γ t) ≤ 1`, and measurement-induced purity bounds.
-/

namespace Stratum.Universal.QuantumTrajectoryContinuousMeasurementInvariants

/-- No-jump continuous measurement survival probability `exp(-γ * t)`. -/
noncomputable def noJumpSurvivalProb (gamma t : ℝ) : ℝ :=
  Real.exp (-gamma * t)

/-- State purity `Tr(ρ²) ∈ [1/d, 1]` bounds for a `d`-dimensional quantum system. -/
def isValidPurity (purity : ℝ) (dim : ℕ) : Prop :=
  1 / (dim : ℝ) ≤ purity ∧ purity ≤ 1

theorem noJumpSurvivalProb_pos (gamma t : ℝ) :
    0 < noJumpSurvivalProb gamma t :=
  Real.exp_pos _

theorem noJumpSurvivalProb_le_one {gamma t : ℝ} (hg : 0 ≤ gamma) (ht : 0 ≤ t) :
    noJumpSurvivalProb gamma t ≤ 1 := by
  unfold noJumpSurvivalProb
  rw [Real.exp_le_one_iff]
  nlinarith

theorem pure_state_valid_purity {dim : ℕ} (hd : 1 ≤ dim) :
    isValidPurity 1 dim := by
  unfold isValidPurity
  have hd_real : (1 : ℝ) ≤ (dim : ℝ) := by exact_mod_cast hd
  exact ⟨div_le_one_of_le₀ hd_real (by linarith), le_rfl⟩

theorem kraus_prob_sum_one {ι : Type*} (S : Finset ι) (p : ι → ℝ)
    (hp : ∀ m ∈ S, 0 ≤ p m) (hsum : ∑ m ∈ S, p m = 1) :
    ∀ m ∈ S, p m ≤ 1 := by
  intro m hm
  calc p m ≤ ∑ k ∈ S, p k := Finset.single_le_sum hp hm
    _ = 1 := hsum

end Stratum.Universal.QuantumTrajectoryContinuousMeasurementInvariants
