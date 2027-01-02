import Mathlib

/-!
  # Formal Verification of HamiltonianStateSpaceInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of Hamiltonian state-space models (SSMs):
  non-negativity and zero-characterization of harmonic oscillator energy,
  identity at `(c, s) = (1, 0)`, and exact energy conservation under
  unit-circle symplectic state-space rotations `c² + s² = 1`.
-/

namespace Stratum.Universal.HamiltonianStateSpaceInvariants

/-- Harmonic state-space oscillator `(q, p)` with natural frequency `ω > 0`. -/
@[ext]
structure HarmonicSSMState where
  q : ℝ
  p : ℝ
  ω : ℝ
  h_ω : 0 < ω

/-- Total Hamiltonian energy `(p² + (ω q)²) / 2`. -/
noncomputable def hamiltonianEnergy (s : HarmonicSSMState) : ℝ :=
  (s.p ^ 2 + (s.ω * s.q) ^ 2) / 2

/-- Symplectic rotation step parameterized by `(c, sn)`. -/
noncomputable def ssmRotateStep (c sn : ℝ) (s : HarmonicSSMState) : HarmonicSSMState where
  q := c * s.q + (sn / s.ω) * s.p
  p := -sn * s.ω * s.q + c * s.p
  ω := s.ω
  h_ω := s.h_ω

/-- Hamiltonian state-space energy is always non-negative. -/
theorem hamiltonianEnergy_nonneg (s : HarmonicSSMState) :
    0 ≤ hamiltonianEnergy s := by
  unfold hamiltonianEnergy
  positivity

/-- Hamiltonian energy vanishes iff both position `q` and momentum `p` are zero. -/
theorem hamiltonianEnergy_zero_iff (s : HarmonicSSMState) :
    hamiltonianEnergy s = 0 ↔ s.q = 0 ∧ s.p = 0 := by
  unfold hamiltonianEnergy
  constructor
  · intro h
    have hsum : s.p ^ 2 + (s.ω * s.q) ^ 2 = 0 := by linarith
    have hp : s.p ^ 2 = 0 := by nlinarith [sq_nonneg s.p, sq_nonneg (s.ω * s.q)]
    have hq_scaled : (s.ω * s.q) ^ 2 = 0 := by nlinarith [sq_nonneg s.p, sq_nonneg (s.ω * s.q)]
    have hq0 : s.ω * s.q = 0 := sq_eq_zero_iff.mp hq_scaled
    have hq : s.q = 0 := (mul_eq_zero.mp hq0).resolve_left (ne_of_gt s.h_ω)
    exact ⟨hq, sq_eq_zero_iff.mp hp⟩
  · rintro ⟨hq, hp⟩
    simp [hq, hp]

/-- Unit-circle symplectic rotations (`c² + sn² = 1`) conserve Hamiltonian energy exactly. -/
theorem ssmRotateStep_conserves_energy (c sn : ℝ) (s : HarmonicSSMState)
    (h_unit : c ^ 2 + sn ^ 2 = 1) :
    hamiltonianEnergy (ssmRotateStep c sn s) = hamiltonianEnergy s := by
  unfold hamiltonianEnergy ssmRotateStep
  dsimp only
  have h_ne : s.ω ≠ 0 := ne_of_gt s.h_ω
  have h_eq : (-sn * s.ω * s.q + c * s.p) ^ 2 +
        (s.ω * (c * s.q + sn / s.ω * s.p)) ^ 2 =
      (c ^ 2 + sn ^ 2) * (s.p ^ 2 + (s.ω * s.q) ^ 2) := by
    field_simp [h_ne]
    ring
  rw [h_eq, h_unit, one_mul]

/-- Rotation by `(c = 1, sn = 0)` acts as the exact identity on the state. -/
theorem ssmRotateStep_identity (s : HarmonicSSMState) :
    ssmRotateStep 1 0 s = s := by
  unfold ssmRotateStep
  ext <;> simp

end Stratum.Universal.HamiltonianStateSpaceInvariants
