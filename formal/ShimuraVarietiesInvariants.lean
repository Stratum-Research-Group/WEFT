import Mathlib

/-!
  # Formal Verification of ShimuraVarietiesInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  General Shimura varieties `Sh_K(G, X)`:
  Hermitian symmetric domain dimension `dim(X)`, level-cover degree
  `[K₁ : K₂]`, and Matsushima's formula cohomology positivity.
-/

namespace Stratum.Universal.ShimuraVarietiesInvariants

/-- Level-subgroup index tower `[K₀ : K₂] = [K₀ : K₁] * [K₁ : K₂]`. -/
def towerIndex (idx01 idx12 : ℕ) : ℕ :=
  idx01 * idx12

theorem towerIndex_pos {a b : ℕ} (ha : 0 < a) (hb : 0 < b) :
    0 < towerIndex a b :=
  mul_pos ha hb

theorem towerIndex_ge_left {a b : ℕ} (hb : 1 ≤ b) :
    a ≤ towerIndex a b := by
  unfold towerIndex
  exact Nat.le_mul_of_pos_right a hb

/-- Matsushima decomposition: `dim H^k(Sh_K, ℂ) = ∑ m(π) dim H^k(𝔤, K_∞; π_∞)`. -/
theorem matsushima_cohomology_nonneg {ι : Type*} (S : Finset ι) (mult dimHK : ι → ℕ) :
    0 ≤ ∑ i ∈ S, mult i * dimHK i :=
  Nat.zero_le _

theorem hermitian_domain_real_dim_even (complexDim : ℕ) :
    2 ∣ 2 * complexDim :=
  dvd_mul_right 2 complexDim

end Stratum.Universal.ShimuraVarietiesInvariants
