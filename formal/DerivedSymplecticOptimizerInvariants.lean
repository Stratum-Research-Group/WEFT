import Mathlib

/-!
  # Formal Verification of DerivedSymplecticOptimizerInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of symplectic momentum optimization:
  kinetic energy non-negativity, momentum energy contraction at zero gradient
  for `β ∈ [0, 1]`, stationary fixed-point invariance, and exact step displacement.
-/

namespace Stratum.Universal.DerivedSymplecticOptimizerInvariants

/-- Scalar symplectic momentum optimizer state `(theta, vel)`. -/
@[ext]
structure SymplecticOptState where
  theta : ℝ
  vel : ℝ

/-- Symplectic momentum update with step size `η`, momentum `β`, and gradient `grad`. -/
def symplecticMomentumStep (η β grad : ℝ) (s : SymplecticOptState) : SymplecticOptState where
  theta := s.theta + (β * s.vel - η * grad)
  vel := β * s.vel - η * grad

/-- Optimizer kinetic energy `vel² / 2`. -/
noncomputable def optKineticEnergy (s : SymplecticOptState) : ℝ :=
  s.vel ^ 2 / 2

/-- Optimizer kinetic energy is always non-negative. -/
theorem optKineticEnergy_nonneg (s : SymplecticOptState) :
    0 ≤ optKineticEnergy s := by
  unfold optKineticEnergy
  positivity

/-- At zero gradient (`grad = 0`), momentum `β ∈ [0, 1]` contracts kinetic energy. -/
theorem symplectic_zero_grad_momentum_decay (η β : ℝ) (s : SymplecticOptState)
    (hβ0 : 0 ≤ β) (hβ1 : β ≤ 1) :
    optKineticEnergy (symplecticMomentumStep η β 0 s) ≤ optKineticEnergy s := by
  unfold optKineticEnergy symplecticMomentumStep
  dsimp only
  simp only [mul_zero, sub_zero]
  have h_sq : β ^ 2 ≤ 1 := by nlinarith
  have h_eq : (β * s.vel) ^ 2 / 2 = β ^ 2 * (s.vel ^ 2 / 2) := by ring
  rw [h_eq]
  calc
    β ^ 2 * (s.vel ^ 2 / 2) ≤ 1 * (s.vel ^ 2 / 2) :=
      mul_le_mul_of_nonneg_right h_sq (by positivity)
    _ = s.vel ^ 2 / 2 := one_mul _

/-- A zero-velocity state at zero gradient is an exact fixed point of the optimizer. -/
theorem symplectic_stationary_fixed_point (η β θ : ℝ) :
    symplecticMomentumStep η β 0 ⟨θ, 0⟩ = ⟨θ, 0⟩ := by
  unfold symplecticMomentumStep
  ext <;> dsimp only <;> ring

/-- Parameter displacement in one step equals `β * vel - η * grad`. -/
theorem symplectic_step_displacement (η β grad : ℝ) (s : SymplecticOptState) :
    (symplecticMomentumStep η β grad s).theta - s.theta = β * s.vel - η * grad := by
  unfold symplecticMomentumStep
  dsimp only
  ring

end Stratum.Universal.DerivedSymplecticOptimizerInvariants
