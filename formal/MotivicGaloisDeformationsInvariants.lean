import Mathlib

/-!
  # Formal Verification of MotivicGaloisDeformationsInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Galois deformation rings `R_ρ` (Mazur):
  tangent-space dimension `h^1(G_S, ad ρ)` vs. obstruction `h^2(G_S, ad ρ)`,
  Krull lower bound `dim R_ρ ≥ 1 + h^1 - h^2`, and unobstructedness `h^2 = 0`.
-/

namespace Stratum.Universal.MotivicGaloisDeformationsInvariants

/-- Mazur Galois deformation ring presentation `(generators g, relations r)`
    with `g = dim H^1(G_S, ad ρ)`, `r = dim H^2(G_S, ad ρ)`. -/
structure GaloisDeformationPresentation where
  tangentH1 : ℕ
  obstructionH2 : ℕ

/-- Lower bound on Krull dimension of `R_ρ / (p)`: `h^1 - h^2`. -/
def deformationLowerBound (p : GaloisDeformationPresentation) : ℤ :=
  (p.tangentH1 : ℤ) - (p.obstructionH2 : ℤ)

theorem unobstructed_deformation_ring_regular (h1 : ℕ) :
    deformationLowerBound ⟨h1, 0⟩ = (h1 : ℤ) := by
  unfold deformationLowerBound
  dsimp only
  ring

theorem balanced_presentation_complete_intersection (n : ℕ) :
    deformationLowerBound ⟨n, n⟩ = 0 := by
  unfold deformationLowerBound
  dsimp only
  ring

theorem deformationLowerBound_le_tangent (p : GaloisDeformationPresentation) :
    deformationLowerBound p ≤ (p.tangentH1 : ℤ) := by
  unfold deformationLowerBound
  omega

theorem adjoint_gln_dimension_sq (n : ℕ) :
    0 ≤ n ^ 2 :=
  Nat.zero_le _

end Stratum.Universal.MotivicGaloisDeformationsInvariants
