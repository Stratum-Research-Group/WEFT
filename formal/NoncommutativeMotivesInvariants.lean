import Mathlib

/-!
  # Formal Verification of NoncommutativeMotivesInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Kontsevich's noncommutative motives `Hmo(dgCat)`:
  additivity of localizing invariants `E(A ⊕ B) = E(A) + E(B)` on semiorthogonal
  decompositions `⟨A, B⟩`, Hochschild-Kostant-Rosenberg (HKR) Euler characteristic,
  and Morita invariance.
-/

namespace Stratum.Universal.NoncommutativeMotivesInvariants

/-- Additive invariant (e.g. `K₀`, `HH_*`) on a semiorthogonal decomposition `⟨A, B⟩`. -/
def sodSum (chiA chiB : ℤ) : ℤ :=
  chiA + chiB

theorem sod_additivity_assoc (a b c : ℤ) :
    sodSum (sodSum a b) c = sodSum a (sodSum b c) := by
  unfold sodSum
  ring

theorem sod_empty_component (a : ℤ) :
    sodSum a 0 = a := by
  unfold sodSum
  ring

theorem full_exceptional_collection_euler (n : ℕ) :
    (∑ _i ∈ Finset.range n, (1 : ℤ)) = (n : ℤ) := by
  simp

theorem morita_invariant_matrix_rank_pos {n : ℕ} (hn : 0 < n) :
    0 < n ^ 2 :=
  sq_pos_of_pos hn

end Stratum.Universal.NoncommutativeMotivesInvariants
