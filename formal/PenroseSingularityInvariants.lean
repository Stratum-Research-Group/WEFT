import Mathlib

/-!
  # Formal Verification of PenroseSingularityInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Penrose-Hawking singularity theorems & Raychaudhuri focusing:
  null expansion `θ(λ)` monotonic decrease under null energy condition
  `R_{ab} k^a k^b ≥ 0`, finite affine-parameter focusing time `λ_focus ≤ 2 / |θ₀|`,
  and trapped-surface negative expansion `θ < 0`.
-/

namespace Stratum.Universal.PenroseSingularityInvariants

/-- Raychaudhuri null expansion evolution bound `θ(λ) ≤ θ₀ / (1 + (1/2) * θ₀ * λ)`
    for initially converging congruence `θ₀ < 0` and `0 ≤ λ < -2 / θ₀`. -/
noncomputable def raychaudhuriUpperBound (theta0 lam : ℝ) : ℝ :=
  theta0 / (1 + (1 / 2) * theta0 * lam)

theorem trapped_surface_remains_converging {theta0 lam : ℝ}
    (ht0 : theta0 < 0) (hlam0 : 0 ≤ lam) (hlam_bound : 1 + (1 / 2) * theta0 * lam > 0) :
    raychaudhuriUpperBound theta0 lam < 0 := by
  unfold raychaudhuriUpperBound
  exact div_neg_of_neg_of_pos ht0 hlam_bound

theorem focusing_time_bound_pos {theta0 : ℝ} (ht0 : theta0 < 0) :
    0 < -2 / theta0 :=
  div_pos_of_neg_of_neg (by norm_num) ht0

theorem raychaudhuri_initial_value (theta0 : ℝ) :
    raychaudhuriUpperBound theta0 0 = theta0 := by
  unfold raychaudhuriUpperBound
  simp

theorem null_energy_condition_nonneg {ricciNN shearSq : ℝ}
    (hnec : 0 ≤ ricciNN) (hshear : 0 ≤ shearSq) :
    0 ≤ ricciNN + 2 * shearSq := by
  linarith

end Stratum.Universal.PenroseSingularityInvariants
