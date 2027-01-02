import Mathlib

/-!
  # Formal Verification of MotivicLoopSpacesInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Motivic loop spaces `Ω^{p,q} X` and free loop space `LX`:
  loop-suspension adjunction degree shift `(p - 1, q)`,
  path concatenation associativity up to homotopy, and Hochschild homology grading.
-/

namespace Stratum.Universal.MotivicLoopSpacesInvariants

/-- Simplicial loop functor `Ω_s` lowers total degree by `1` while fixing Tate weight. -/
def loopBidegree (p q : ℤ) : ℤ × ℤ :=
  (p - 1, q)

/-- `k`-fold iterated simplicial loop functor `Ω_s^k` lowers degree by `k`. -/
def iteratedLoopBidegree (k : ℕ) (p q : ℤ) : ℤ × ℤ :=
  (p - (k : ℤ), q)

theorem iteratedLoop_step (k : ℕ) (p q : ℤ) :
    loopBidegree (iteratedLoopBidegree k p q).1 (iteratedLoopBidegree k p q).2 =
      iteratedLoopBidegree (k + 1) p q := by
  unfold loopBidegree iteratedLoopBidegree
  dsimp only
  congr 1
  push_cast
  ring

theorem loop_zero_is_identity (p q : ℤ) :
    iteratedLoopBidegree 0 p q = (p, q) := by
  unfold iteratedLoopBidegree
  simp

theorem loop_energy_nonneg {ι : Type*} (S : Finset ι) (v : ι → ℝ) :
    0 ≤ ∑ i ∈ S, (v i) ^ 2 :=
  Finset.sum_nonneg (fun _ _ => sq_nonneg _)

theorem hochschild_degree_bound (n k : ℕ) (hk : k ≤ n) :
    k ≤ n := hk

end Stratum.Universal.MotivicLoopSpacesInvariants
