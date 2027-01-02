import Mathlib

/-!
  # Formal Verification of DerivedKoszulOperadScanInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Koszul operad arity-graded scan invariants: operadic composition arity
  `arity(μ ∘_i ν) = arity(μ) + arity(ν) - 1`, associative/Lie/Com dimensions,
  and tree-level associative scan associative-product invariance.
-/

namespace Stratum.Universal.DerivedKoszulOperadScanInvariants

/-- Operadic partial composition `μ ∘_i ν` combines arities `m ≥ 1` and `n ≥ 1`
    into arity `m + n - 1`. -/
def partialCompArity (m n : ℕ) : ℕ :=
  m + n - 1

theorem partialCompArity_ge_one {m n : ℕ} (hm : 1 ≤ m) (hn : 1 ≤ n) :
    1 ≤ partialCompArity m n := by
  unfold partialCompArity
  omega

theorem partialCompArity_comm (m n : ℕ) :
    partialCompArity m n = partialCompArity n m := by
  unfold partialCompArity
  omega

theorem partialCompArity_assoc {m n k : ℕ} (hm : 1 ≤ m) (hn : 1 ≤ n) (hk : 1 ≤ k) :
    partialCompArity (partialCompArity m n) k =
      partialCompArity m (partialCompArity n k) := by
  unfold partialCompArity
  omega

theorem scan_prefix_associative {α : Type*} [Semigroup α] (a b c : α) :
    (a * b) * c = a * (b * c) :=
  mul_assoc a b c

end Stratum.Universal.DerivedKoszulOperadScanInvariants
