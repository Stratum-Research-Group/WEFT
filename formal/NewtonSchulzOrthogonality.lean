import Mathlib

/-!
  # Formal Verification of NewtonSchulzOrthogonality (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Newton-Schulz matrix orthogonalization iteration `X_{k+1} = 1/2 X_k (3I - X_k^T X_k)`:
  scalar singular-value polynomial `p(σ) = σ (3 - σ²) / 2`,
  quadratic error convergence `1 - p(σ)² = (1 - σ²)² (1 + σ²/2) ...`
  actually `1 - p(σ) = (1 - σ)² (1 + σ/2)`? No: `1 - σ(3-σ²)/2 = (σ - 1)² (σ + 2) / 2`!
-/

namespace Stratum.Universal.NewtonSchulzOrthogonality

/-- Scalar singular-value Newton-Schulz map `p(σ) = σ * (3 - σ²) / 2`. -/
noncomputable def newtonSchulzStep (sigma : ℝ) : ℝ :=
  sigma * (3 - sigma ^ 2) / 2

theorem newtonSchulz_residual_identity (sigma : ℝ) :
    1 - newtonSchulzStep sigma = (1 - sigma) ^ 2 * (sigma + 2) / 2 := by
  unfold newtonSchulzStep
  ring

theorem newtonSchulz_fixed_point_one :
    newtonSchulzStep 1 = 1 := by
  unfold newtonSchulzStep
  norm_num

theorem newtonSchulz_preserves_unit_interval {sigma : ℝ} (hs0 : 0 ≤ sigma) (hs1 : sigma ≤ 1) :
    0 ≤ newtonSchulzStep sigma ∧ newtonSchulzStep sigma ≤ 1 := by
  unfold newtonSchulzStep
  constructor
  · have h3 : 0 ≤ 3 - sigma ^ 2 := by nlinarith
    positivity
  · have hres : 0 ≤ (1 - sigma) ^ 2 * (sigma + 2) / 2 := by positivity
    have hid : 1 - sigma * (3 - sigma ^ 2) / 2 = (1 - sigma) ^ 2 * (sigma + 2) / 2 := by ring
    linarith

theorem newtonSchulz_strictly_improves {sigma : ℝ} (hs0 : 0 < sigma) (hs1 : sigma < 1) :
    sigma < newtonSchulzStep sigma := by
  unfold newtonSchulzStep
  have hdiff : sigma * (3 - sigma ^ 2) / 2 - sigma = sigma * (1 - sigma ^ 2) / 2 := by ring
  have hpos : 0 < sigma * (1 - sigma ^ 2) / 2 := by
    have h1 : 0 < 1 - sigma ^ 2 := by nlinarith
    positivity
  linarith

end Stratum.Universal.NewtonSchulzOrthogonality
