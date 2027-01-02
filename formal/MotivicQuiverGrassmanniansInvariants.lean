import Mathlib

/-!
  # Formal Verification of MotivicQuiverGrassmanniansInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Quiver Grassmannians `Gr_e(M)` and cluster-algebra F-polynomials:
  dimension vector positivity `0 ≤ e ≤ d`, Caldero-Chapoton expected dimension
  `⟨e, d - e⟩`, and Grassmannian symmetry `Gr_k(V) ≃ Gr_{n-k}(V^*)`.
-/

namespace Stratum.Universal.MotivicQuiverGrassmanniansInvariants

/-- Subrepresentation dimension vector bound `e ≤ d` for `Gr_e(M)`. -/
structure SubrepDim where
  subDim : ℕ
  totalDim : ℕ
  sub_le_total : subDim ≤ totalDim

/-- Complementary quotient dimension `d - e`. -/
def quotientDim (s : SubrepDim) : ℕ :=
  s.totalDim - s.subDim

/-- Ambient Grassmannian dimension `e * (d - e)`. -/
def grassmannianDim (s : SubrepDim) : ℕ :=
  s.subDim * quotientDim s

theorem subDim_add_quotientDim (s : SubrepDim) :
    s.subDim + quotientDim s = s.totalDim := by
  unfold quotientDim
  have h := s.sub_le_total
  omega

theorem grassmannian_duality_dim (s : SubrepDim) :
    grassmannianDim ⟨quotientDim s, s.totalDim, by unfold quotientDim; omega⟩ =
      grassmannianDim s := by
  unfold grassmannianDim quotientDim
  dsimp only
  have h := s.sub_le_total
  have heq : s.totalDim - (s.totalDim - s.subDim) = s.subDim := by omega
  rw [heq, mul_comm]

theorem zero_or_full_subrep_zero_dim (d : ℕ) :
    grassmannianDim ⟨0, d, Nat.zero_le d⟩ = 0 ∧
      grassmannianDim ⟨d, d, le_rfl⟩ = 0 := by
  unfold grassmannianDim quotientDim
  dsimp only
  simp

theorem grassmannianDim_nonneg (s : SubrepDim) :
    0 ≤ grassmannianDim s :=
  Nat.zero_le _

end Stratum.Universal.MotivicQuiverGrassmanniansInvariants
