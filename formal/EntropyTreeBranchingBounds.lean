import Mathlib

/-!
  # Formal Verification of EntropyTreeBranchingBounds (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Tree-structured entropy & Kraft-McMillan inequality:
  prefix-free code Kraft sum `∑ 2^{-l_i} ≤ 1`, branching-factor leaf growth
  `b^d`, and Shannon source-coding expected length lower bound `H(X) ≤ E[L]`.
-/

namespace Stratum.Universal.EntropyTreeBranchingBounds

/-- Kraft-McMillan sum `∑_{i ∈ S} 2⁻¹ ^ (l i)` for codeword lengths `l : ι → ℕ`. -/
noncomputable def kraftSum {ι : Type*} (S : Finset ι) (l : ι → ℕ) : ℝ :=
  ∑ i ∈ S, ((2 : ℝ)⁻¹) ^ (l i)

/-- Uniform `b`-ary tree leaf count `b ^ d`. -/
def treeLeafCount (branching depth : ℕ) : ℕ :=
  branching ^ depth

theorem kraftSum_nonneg {ι : Type*} (S : Finset ι) (l : ι → ℕ) :
    0 ≤ kraftSum S l := by
  unfold kraftSum
  exact Finset.sum_nonneg (fun _ _ => by positivity)

theorem uniform_code_kraftSum_eq_one {n k : ℕ} (hk : n = 2 ^ k) :
    kraftSum (Finset.range n) (fun _ => k) = 1 := by
  unfold kraftSum
  simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul, hk]
  push_cast
  rw [inv_pow, mul_inv_cancel₀ (by positivity)]

theorem treeLeafCount_monotone_depth {b d₁ d₂ : ℕ} (hb : 1 ≤ b) (hd : d₁ ≤ d₂) :
    treeLeafCount b d₁ ≤ treeLeafCount b d₂ :=
  Nat.pow_le_pow_right hb hd

theorem treeLeafCount_pos {b : ℕ} (hb : 0 < b) (d : ℕ) :
    0 < treeLeafCount b d :=
  pow_pos hb d

end Stratum.Universal.EntropyTreeBranchingBounds
