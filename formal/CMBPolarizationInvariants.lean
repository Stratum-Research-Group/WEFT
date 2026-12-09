import Mathlib

/-!
  # Formal Verification of CMBPolarizationInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Cosmic Microwave Background Stokes parameters (I, Q, U), polarization
  fraction p = √(Q² + U²)/I ≤ 1, and E/B-mode power spectrum non-negativity.
-/

namespace Stratum.Universal.CMBPolarizationInvariants

/-- Linear polarization Stokes vector `(I, Q, U)` with positive intensity `I > 0`
    and physical realizability `Q² + U² ≤ I²`. -/
structure StokesVector where
  I : ℝ
  Q : ℝ
  U : ℝ
  I_pos : 0 < I
  physical : Q ^ 2 + U ^ 2 ≤ I ^ 2

/-- Linear polarization amplitude `P = √(Q² + U²)`. -/
noncomputable def polarizationAmplitude (s : StokesVector) : ℝ :=
  Real.sqrt (s.Q ^ 2 + s.U ^ 2)

/-- Fractional linear polarization `p = √(Q² + U²) / I`. -/
noncomputable def polarizationFraction (s : StokesVector) : ℝ :=
  polarizationAmplitude s / s.I

theorem polarizationAmplitude_nonneg (s : StokesVector) :
    0 ≤ polarizationAmplitude s :=
  Real.sqrt_nonneg _

theorem polarizationFraction_le_one (s : StokesVector) :
    polarizationFraction s ≤ 1 := by
  unfold polarizationFraction polarizationAmplitude
  rw [div_le_one s.I_pos]
  calc Real.sqrt (s.Q ^ 2 + s.U ^ 2)
      ≤ Real.sqrt (s.I ^ 2) := Real.sqrt_le_sqrt s.physical
    _ = s.I := Real.sqrt_sq (le_of_lt s.I_pos)

theorem polarizationAmplitude_rot_invariant (Q U theta : ℝ) :
    (Q * Real.cos (2 * theta) + U * Real.sin (2 * theta)) ^ 2 +
      (-Q * Real.sin (2 * theta) + U * Real.cos (2 * theta)) ^ 2 =
      Q ^ 2 + U ^ 2 := by
  have hsc := Real.sin_sq_add_cos_sq (2 * theta)
  calc (Q * Real.cos (2 * theta) + U * Real.sin (2 * theta)) ^ 2 +
        (-Q * Real.sin (2 * theta) + U * Real.cos (2 * theta)) ^ 2
      = (Q ^ 2 + U ^ 2) * (Real.sin (2 * theta) ^ 2 + Real.cos (2 * theta) ^ 2) := by ring
    _ = Q ^ 2 + U ^ 2 := by rw [hsc, mul_one]

theorem total_power_nonneg (C_EE C_BB : ℝ) (hE : 0 ≤ C_EE) (hB : 0 ≤ C_BB) :
    0 ≤ C_EE + C_BB :=
  add_nonneg hE hB

end Stratum.Universal.CMBPolarizationInvariants
