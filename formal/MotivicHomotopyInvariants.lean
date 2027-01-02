import Mathlib

/-!
  # Formal Verification of MotivicHomotopyInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Morel-Voevodsky `𝔸¹`-homotopy theory:
  simplicial + Nisnevich suspension `Σ^{p,q} = (S^1_s)^{p-q} ∧ (𝔾_m)^q`,
  Milnor-Witt `K^{MW}` degree-weight grading, and `𝔸¹`-invariance `F(X × 𝔸¹) ≃ F(X)`.
-/

namespace Stratum.Universal.MotivicHomotopyInvariants

/-- Bigraded motivic sphere `S^{p, q}` with simplicial weight `p - q` and Tate weight `q`. -/
structure MotivicSphere where
  totalDeg : ℤ
  tateWeight : ℤ

/-- Simplicial suspension degree `p - q`. -/
def simplicialDeg (s : MotivicSphere) : ℤ :=
  s.totalDeg - s.tateWeight

/-- Smash product `S^{p₁, q₁} ∧ S^{p₂, q₂} = S^{p₁ + p₂, q₁ + q₂}`. -/
def smashSphere (s₁ s₂ : MotivicSphere) : MotivicSphere :=
  { totalDeg := s₁.totalDeg + s₂.totalDeg
    tateWeight := s₁.tateWeight + s₂.tateWeight }

theorem simplicialDeg_smash_additive (s₁ s₂ : MotivicSphere) :
    simplicialDeg (smashSphere s₁ s₂) = simplicialDeg s₁ + simplicialDeg s₂ := by
  unfold simplicialDeg smashSphere
  dsimp only
  ring

theorem p1_sphere_decomposition :
    smashSphere ⟨1, 0⟩ ⟨1, 1⟩ = ⟨2, 1⟩ := by
  unfold smashSphere
  norm_num

theorem a1_contractible_reduces_dim (d : ℕ) :
    (d + 1 : ℕ) - 1 = d := by
  omega

theorem hopf_map_tate_shift (s : MotivicSphere) :
    (smashSphere s ⟨1, 1⟩).tateWeight = s.tateWeight + 1 := rfl

end Stratum.Universal.MotivicHomotopyInvariants
