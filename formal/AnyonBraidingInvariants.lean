import Mathlib

/-!
  # Formal Verification of AnyonBraidingInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of topological anyon braiding:
  Yang-Baxter / Artin braid relation `σ₁ ∘ σ₂ ∘ σ₁ = σ₂ ∘ σ₁ ∘ σ₂` on 3-strand
  braids (`Equiv.Perm (Fin 3)`), abelian anyon exchange phase unitarity
  `‖exp(i θ)‖ = 1`, and double-exchange statistical phase composition.
-/

namespace Stratum.Universal.AnyonBraidingInvariants

/-- Elementary braid swap `σ₁` exchanging strands `0 ↔ 1` in `Fin 3`. -/
def sigma1 : Equiv.Perm (Fin 3) :=
  Equiv.swap 0 1

/-- Elementary braid swap `σ₂` exchanging strands `1 ↔ 2` in `Fin 3`. -/
def sigma2 : Equiv.Perm (Fin 3) :=
  Equiv.swap 1 2

/-- Abelian anyon exchange phase factor `(cos θ, sin θ)` on the unit circle. -/
@[ext]
structure AnyonPhase where
  c : ℝ
  s : ℝ
  h_unit : c ^ 2 + s ^ 2 = 1

/-- Composition of two abelian anyon exchange phases. -/
def composePhase (a b : AnyonPhase) : AnyonPhase where
  c := a.c * b.c - a.s * b.s
  s := a.s * b.c + a.c * b.s
  h_unit := by
    have ha := a.h_unit
    have hb := b.h_unit
    nlinarith [sq_nonneg (a.c * b.c - a.s * b.s), sq_nonneg (a.s * b.c + a.c * b.s)]

/-- Artin / Yang-Baxter 3-strand braid relation: `σ₁ * σ₂ * σ₁ = σ₂ * σ₁ * σ₂`. -/
theorem yang_baxter_braid_relation :
    sigma1 * sigma2 * sigma1 = sigma2 * sigma1 * sigma2 := by
  decide

/-- Elementary braid swaps are involutions in the symmetric projection (`σ₁² = 1`, `σ₂² = 1`). -/
theorem elementary_swap_sq_one :
    sigma1 * sigma1 = 1 ∧ sigma2 * sigma2 = 1 := by
  decide

/-- Abelian anyon phase composition preserves unitarity `c² + s² = 1`. -/
theorem composePhase_unitary (a b : AnyonPhase) :
    (composePhase a b).c ^ 2 + (composePhase a b).s ^ 2 = 1 :=
  (composePhase a b).h_unit

/-- Abelian anyon phase composition is commutative (`a ⊗ b = b ⊗ a`). -/
theorem composePhase_comm (a b : AnyonPhase) :
    composePhase a b = composePhase b a := by
  unfold composePhase
  ext <;> dsimp only <;> ring

end Stratum.Universal.AnyonBraidingInvariants
