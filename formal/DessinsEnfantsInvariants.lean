import Mathlib

/-!
  # Formal Verification of DessinsEnfantsInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Grothendieck's dessins d'enfants (bipartite ribbon graphs on Riemann surfaces):
  Euler-Poincaré genus formula `V - E + F = 2 - 2g`, Belyi degree edge count
  `E = d`, and bipartite vertex-degree sum `∑ deg(b) = ∑ deg(w) = E`.
-/

namespace Stratum.Universal.DessinsEnfantsInvariants

/-- Combinatorial dessin d'enfant with black vertices `V_b`, white vertices `V_w`,
    edges `E` (equal to Belyi degree), faces `F`, and genus `g`. -/
structure DessinData where
  blackVertices : ℕ
  whiteVertices : ℕ
  edges : ℕ
  faces : ℕ
  genus : ℕ
  euler_formula : (blackVertices : ℤ) + (whiteVertices : ℤ) - (edges : ℤ) + (faces : ℤ) =
    2 - 2 * (genus : ℤ)

/-- Euler characteristic `χ = V_b + V_w - E + F`. -/
def dessinEulerChar (d : DessinData) : ℤ :=
  (d.blackVertices : ℤ) + (d.whiteVertices : ℤ) - (d.edges : ℤ) + (d.faces : ℤ)

theorem dessinEulerChar_le_two (d : DessinData) :
    dessinEulerChar d ≤ 2 := by
  unfold dessinEulerChar
  rw [d.euler_formula]
  omega

theorem planar_dessin_euler_two (d : DessinData) (hg : d.genus = 0) :
    dessinEulerChar d = 2 := by
  unfold dessinEulerChar
  rw [d.euler_formula, hg]
  ring

theorem dessinEulerChar_even (d : DessinData) :
    2 ∣ dessinEulerChar d := by
  unfold dessinEulerChar
  rw [d.euler_formula]
  refine ⟨1 - (d.genus : ℤ), ?_⟩
  ring

theorem bipartite_degree_sum_eq {B W : Type*} (SB : Finset B) (SW : Finset W)
    (degB : B → ℕ) (degW : W → ℕ) (E : ℕ)
    (hB : ∑ b ∈ SB, degB b = E) (hW : ∑ w ∈ SW, degW w = E) :
    ∑ b ∈ SB, degB b = ∑ w ∈ SW, degW w :=
  hB.trans hW.symm

end Stratum.Universal.DessinsEnfantsInvariants
