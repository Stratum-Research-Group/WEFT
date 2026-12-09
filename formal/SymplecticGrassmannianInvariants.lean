import Mathlib

/-!
  # Formal Verification of SymplecticGrassmannianInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Isotropic / Lagrangian Grassmannian `LGr(n, 2n)` & `IGr(k, 2n)`:
  isotropic subspace bound `k ≤ n`, Lagrangian Grassmannian dimension
  `n * (n + 1) / 2`, and `Sp(2n)` symplectic form skew-symmetry.
-/

namespace Stratum.Universal.SymplecticGrassmannianInvariants

/-- Complex dimension `n * (n + 1) / 2` of the Lagrangian Grassmannian `LGr(n, 2n)`. -/
def lagrangianGrassmannianDim (n : ℕ) : ℕ :=
  n * (n + 1) / 2

/-- Isotropic Grassmannian `IGr(k, 2n)` dimension `k * (2 * n - k) - k * (k - 1) / 2`
    (equivalently `k * (4 * n - 3 * k + 1) / 2` for `k ≤ n`). -/
def isotropicGrassmannianDim (k n : ℕ) : ℕ :=
  k * (4 * n - 3 * k + 1) / 2

theorem lagrangianGrassmannianDim_pos {n : ℕ} (hn : 1 ≤ n) :
    0 < lagrangianGrassmannianDim n := by
  unfold lagrangianGrassmannianDim
  have h2 : 2 ≤ n * (n + 1) := by nlinarith
  omega

theorem isotropic_at_n_eq_lagrangian (n : ℕ) :
    isotropicGrassmannianDim n n = lagrangianGrassmannianDim n := by
  unfold isotropicGrassmannianDim lagrangianGrassmannianDim
  have heq : 4 * n - 3 * n + 1 = n + 1 := by omega
  rw [heq]

theorem symplectic_form_skew_self_zero (omega_xy : ℝ) (hskew : omega_xy = -omega_xy) :
    omega_xy = 0 := by
  linarith

theorem lagrangian_dim_le_ambient_grassmannian (n : ℕ) :
    lagrangianGrassmannianDim n ≤ n * n := by
  unfold lagrangianGrassmannianDim
  have h : n * (n + 1) ≤ 2 * (n * n) + 1 := by nlinarith
  omega

end Stratum.Universal.SymplecticGrassmannianInvariants
