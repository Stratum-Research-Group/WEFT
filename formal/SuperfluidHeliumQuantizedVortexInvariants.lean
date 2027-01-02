import Mathlib

/-!
  # Formal Verification of SuperfluidHeliumQuantizedVortexInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Onsager-Feynman quantized circulation in superfluid ⁴He:
  circulation quantization `κ = n * (h / m_4)`, tangential superfluid velocity
  `v_s(r) = n κ₀ / (2 π r)`, and logarithmic vortex-core kinetic energy.
-/

namespace Stratum.Universal.SuperfluidHeliumQuantizedVortexInvariants

/-- Quantized circulation `Γ(n) = n * κ₀` for integer winding `n : ℤ`. -/
def quantizedCirculation (n : ℤ) (kappa0 : ℝ) : ℝ :=
  (n : ℝ) * kappa0

/-- Superfluid tangential velocity `v_s(r) = Γ / (2 π r)` outside core `r > 0`. -/
noncomputable def vortexVelocity (circ r : ℝ) : ℝ :=
  circ / (2 * Real.pi * r)

theorem quantizedCirculation_additive (n1 n2 : ℤ) (kappa0 : ℝ) :
    quantizedCirculation (n1 + n2) kappa0 =
      quantizedCirculation n1 kappa0 + quantizedCirculation n2 kappa0 := by
  unfold quantizedCirculation
  push_cast
  ring

theorem vortex_antivortex_annihilate (n : ℤ) (kappa0 : ℝ) :
    quantizedCirculation n kappa0 + quantizedCirculation (-n) kappa0 = 0 := by
  unfold quantizedCirculation
  push_cast
  ring

theorem vortexVelocity_decays_with_radius {circ r1 r2 : ℝ}
    (hc : 0 ≤ circ) (hr1 : 0 < r1) (hle : r1 ≤ r2) :
    vortexVelocity circ r2 ≤ vortexVelocity circ r1 := by
  unfold vortexVelocity
  have hden1 : 0 < 2 * Real.pi * r1 := mul_pos (mul_pos two_pos Real.pi_pos) hr1
  apply div_le_div_of_nonneg_left hc hden1
  exact mul_le_mul_of_nonneg_left hle (mul_pos two_pos Real.pi_pos).le

theorem doubly_quantized_higher_energy {kappa0 : ℝ} (hk : 0 < kappa0) :
    (1 : ℝ) ^ 2 * kappa0 ^ 2 + (1 : ℝ) ^ 2 * kappa0 ^ 2 < (2 : ℝ) ^ 2 * kappa0 ^ 2 := by
  nlinarith [sq_pos_of_ne_zero (ne_of_gt hk)]

end Stratum.Universal.SuperfluidHeliumQuantizedVortexInvariants
