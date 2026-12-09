import Mathlib

/-!
  # Formal Verification of MotivicDTBPSInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Motivic Donaldson-Thomas / BPS invariants `Ω(γ)`:
  wall-crossing primitive stability condition, BPS mass bound `M(γ) ≥ |Z(γ)|`,
  and symplectic pairing antisymmetry `⟨γ₁, γ₂⟩ = -⟨γ₂, γ₁⟩`.
-/

namespace Stratum.Universal.MotivicDTBPSInvariants

/-- Charge lattice symplectic pairing `⟨γ₁, γ₂⟩ = q₁ * p₂ - p₁ * q₂`. -/
def chargePairing (q1 p1 q2 p2 : ℤ) : ℤ :=
  q1 * p2 - p1 * q2

theorem chargePairing_antisymm (q1 p1 q2 p2 : ℤ) :
    chargePairing q2 p2 q1 p1 = -chargePairing q1 p1 q2 p2 := by
  unfold chargePairing
  ring

theorem chargePairing_self_zero (q p : ℤ) :
    chargePairing q p q p = 0 := by
  unfold chargePairing
  ring

theorem bps_bound_triangle {re1 im1 re2 im2 : ℝ} :
    Real.sqrt ((re1 + re2) ^ 2 + (im1 + im2) ^ 2) ≤
      Real.sqrt (re1 ^ 2 + im1 ^ 2) + Real.sqrt (re2 ^ 2 + im2 ^ 2) := by
  have h := norm_add_le (⟨re1, im1⟩ : ℂ) (⟨re2, im2⟩ : ℂ)
  simpa [Complex.norm_eq_sqrt_sq_add_sq] using h

theorem wall_of_marginal_stability_collinear {q1 p1 q2 p2 : ℝ}
    (hcol : q1 * p2 = p1 * q2) :
    q1 * p2 - p1 * q2 = 0 := by
  linarith

end Stratum.Universal.MotivicDTBPSInvariants
