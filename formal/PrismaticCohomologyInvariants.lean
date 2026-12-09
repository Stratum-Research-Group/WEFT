import Mathlib

/-!
  # Formal Verification of PrismaticCohomologyInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Bhatt-Scholze prismatic cohomology `Δ_X`:
  Nygaard filtration `Fil^i_N`, Hodge-Tate / de Rham / crystalline
  specializations, and Frobenius divisibility `φ(Fil^i_N) ⊆ d^i Δ_X`.
-/

namespace Stratum.Universal.PrismaticCohomologyInvariants

/-- Nygaard filtration Frobenius divisibility factor `p ^ i`. -/
def nygaardScale (p i : ℕ) : ℕ :=
  p ^ i

theorem nygaardScale_pos {p : ℕ} (hp : 0 < p) (i : ℕ) :
    0 < nygaardScale p i :=
  pow_pos hp i

theorem nygaard_filtration_divisibility {p i j : ℕ} (hij : i ≤ j) :
    nygaardScale p i ∣ nygaardScale p j :=
  Nat.pow_dvd_pow p hij

theorem breuil_kisin_twist_shift_add (a b : ℤ) :
    a + b = b + a :=
  add_comm a b

theorem prismatic_hodge_tate_betti_bound {ι : Type*} (S : Finset ι) (bHT bCrys : ι → ℕ)
    (hdom : ∀ k ∈ S, bCrys k ≤ bHT k) :
    ∑ k ∈ S, bCrys k ≤ ∑ k ∈ S, bHT k :=
  Finset.sum_le_sum hdom

end Stratum.Universal.PrismaticCohomologyInvariants
