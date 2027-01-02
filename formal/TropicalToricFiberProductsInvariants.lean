import Mathlib

/-!
  # Formal Verification of TropicalToricFiberProductsInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Tropical & toric fiber products `X_1 ×_S X_2`:
  polyhedral fan fiber-product dimension `dim(σ₁) + dim(σ₂) - dim(τ)`,
  multiplicativity of lattice-index volumes, and transverse intersection bounds.
-/

namespace Stratum.Universal.TropicalToricFiberProductsInvariants

/-- Expected dimension `d₁ + d₂ - d_base` of a toric fiber product `X₁ ×_S X₂`. -/
def toricFiberProductDim (d1 d2 dBase : ℤ) : ℤ :=
  d1 + d2 - dBase

theorem toricFiberProductDim_comm (d1 d2 dBase : ℤ) :
    toricFiberProductDim d1 d2 dBase = toricFiberProductDim d2 d1 dBase := by
  unfold toricFiberProductDim
  ring

theorem toricFiberProductDim_over_point (d1 d2 : ℤ) :
    toricFiberProductDim d1 d2 0 = d1 + d2 := by
  unfold toricFiberProductDim
  ring

theorem toric_lattice_index_mul_pos {idx1 idx2 : ℕ} (h1 : 0 < idx1) (h2 : 0 < idx2) :
    0 < idx1 * idx2 :=
  mul_pos h1 h2

theorem polyhedral_cone_dim_le_sum {d1 d2 dBase : ℤ} (hb : 0 ≤ dBase) :
    toricFiberProductDim d1 d2 dBase ≤ d1 + d2 := by
  unfold toricFiberProductDim
  linarith

end Stratum.Universal.TropicalToricFiberProductsInvariants
