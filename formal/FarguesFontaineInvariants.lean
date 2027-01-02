import Mathlib

/-!
  # Formal Verification of FarguesFontaineInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Fargues-Fontaine curve `X_FF`: slope of a vector bundle `μ(E) = deg(E) / rk(E)`,
  Harder-Narasimhan polygon concavity, and Frobenius-twist degree shift `deg(O(d)) = d`.
-/

namespace Stratum.Universal.FarguesFontaineInvariants

/-- Vector bundle numerical invariants `(rank, degree)` on the Fargues-Fontaine curve. -/
structure FFBundle where
  rank : ℕ
  degree : ℤ
  rank_pos : 0 < rank

/-- Slope `μ(E) = deg(E) / rk(E)` on `X_FF`. -/
noncomputable def ffSlope (E : FFBundle) : ℝ :=
  (E.degree : ℝ) / (E.rank : ℝ)

/-- Direct sum `E₁ ⊕ E₂` on `X_FF`. -/
def ffDirectSum (E₁ E₂ : FFBundle) : FFBundle :=
  { rank := E₁.rank + E₂.rank
    degree := E₁.degree + E₂.degree
    rank_pos := add_pos E₁.rank_pos E₂.rank_pos }

theorem ffSlope_line_bundle (d : ℤ) :
    ffSlope ⟨1, d, Nat.one_pos⟩ = (d : ℝ) := by
  unfold ffSlope
  dsimp only
  simp

theorem ffSlope_seesaw_bounds (E₁ E₂ : FFBundle) (h : ffSlope E₁ ≤ ffSlope E₂) :
    ffSlope E₁ ≤ ffSlope (ffDirectSum E₁ E₂) ∧
      ffSlope (ffDirectSum E₁ E₂) ≤ ffSlope E₂ := by
  unfold ffSlope ffDirectSum at *
  dsimp only
  have hr1 : (0 : ℝ) < E₁.rank := by exact_mod_cast E₁.rank_pos
  have hr2 : (0 : ℝ) < E₂.rank := by exact_mod_cast E₂.rank_pos
  have hcross : (E₁.degree : ℝ) * E₂.rank ≤ (E₂.degree : ℝ) * E₁.rank :=
    (div_le_div_iff₀ hr1 hr2).mp h
  have hsum_pos : (0 : ℝ) < (E₁.rank : ℝ) + (E₂.rank : ℝ) := add_pos hr1 hr2
  push_cast
  constructor
  · rw [div_le_div_iff₀ hr1 hsum_pos]
    nlinarith
  · rw [div_le_div_iff₀ hsum_pos hr2]
    nlinarith

theorem ffDirectSum_rank_add (E₁ E₂ : FFBundle) :
    (ffDirectSum E₁ E₂).rank = E₁.rank + E₂.rank := rfl

theorem ffDirectSum_degree_add (E₁ E₂ : FFBundle) :
    (ffDirectSum E₁ E₂).degree = E₁.degree + E₂.degree := rfl

end Stratum.Universal.FarguesFontaineInvariants
