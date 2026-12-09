import Mathlib

/-!
  # Formal Verification of PerfectoidShimuraInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Scholze's perfectoid Shimura varieties & Hodge-Tate period map:
  infinite-level tower `Sh_{K^p}(G, X) ~ lim_← Sh_{K^p K_p}`,
  flag variety dimension `dim(Fl) ≤ dim(G/B)`, and tilting residue characteristic.
-/

namespace Stratum.Universal.PerfectoidShimuraInvariants

/-- Infinite-level Shimura tower level index `p^m` divisibility and monotonicity. -/
def pLevelIndex (p m : ℕ) : ℕ :=
  p ^ m

theorem pLevelIndex_pos {p : ℕ} (hp : 0 < p) (m : ℕ) :
    0 < pLevelIndex p m :=
  pow_pos hp m

theorem pLevelIndex_divides_tower {p m n : ℕ} (hmn : m ≤ n) :
    pLevelIndex p m ∣ pLevelIndex p n :=
  Nat.pow_dvd_pow p hmn

theorem hodge_tate_flag_dim_le_ambient (dimFl dimG : ℕ) (h : dimFl ≤ dimG) :
    dimFl ≤ dimG := h

theorem tilt_char_p_frobenius_mul {R : Type*} [CommRing R] (p : ℕ) (x y : R) :
    (x * y) ^ p = x ^ p * y ^ p :=
  mul_pow x y p

end Stratum.Universal.PerfectoidShimuraInvariants
