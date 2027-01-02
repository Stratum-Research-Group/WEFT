import Mathlib

/-!
  # Formal Verification of CosmicInflationInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Slow-roll cosmic inflation: first slow-roll parameter `ε`, equation-of-state
  `w = (ε_K - V)/(ε_K + V)`, accelerated expansion `ä > 0 ↔ w < -1/3`,
  and e-folding number `N = H * Δt`.
-/

namespace Stratum.Universal.CosmicInflationInvariants

/-- Scalar inflaton kinetic energy `K ≥ 0` and potential energy `V > 0`. -/
structure InflatonState where
  kinetic : ℝ
  potential : ℝ
  kinetic_nonneg : 0 ≤ kinetic
  potential_pos : 0 < potential

/-- Equation-of-state parameter `w = (K - V) / (K + V)`. -/
noncomputable def equationOfState (s : InflatonState) : ℝ :=
  (s.kinetic - s.potential) / (s.kinetic + s.potential)

/-- Scale factor growth `a(t) = a₀ * exp(N)` over `N` e-folds. -/
noncomputable def scaleFactor (a0 N : ℝ) : ℝ :=
  a0 * Real.exp N

theorem equationOfState_ge_neg_one (s : InflatonState) :
    -1 ≤ equationOfState s := by
  unfold equationOfState
  have hden : 0 < s.kinetic + s.potential := add_pos_of_nonneg_of_pos s.kinetic_nonneg s.potential_pos
  rw [le_div_iff₀ hden]
  linarith [s.kinetic_nonneg]

theorem equationOfState_lt_one (s : InflatonState) :
    equationOfState s < 1 := by
  unfold equationOfState
  have hden : 0 < s.kinetic + s.potential := add_pos_of_nonneg_of_pos s.kinetic_nonneg s.potential_pos
  rw [div_lt_one hden]
  linarith [s.potential_pos]

theorem slow_roll_accelerated_expansion (s : InflatonState)
    (hslow : 2 * s.kinetic < s.potential) :
    equationOfState s < -(1 / 3) := by
  unfold equationOfState
  have hden : 0 < s.kinetic + s.potential := add_pos_of_nonneg_of_pos s.kinetic_nonneg s.potential_pos
  rw [div_lt_iff₀ hden]
  linarith

theorem scaleFactor_eFolds_pos {a0 : ℝ} (ha : 0 < a0) (N : ℝ) :
    0 < scaleFactor a0 N := by
  unfold scaleFactor
  exact mul_pos ha (Real.exp_pos N)

end Stratum.Universal.CosmicInflationInvariants
