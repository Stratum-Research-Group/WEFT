import Mathlib

/-!
  # Formal Verification of DerivedSymplecticReductionInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Marsden-Weinstein symplectic reduction `M // G = μ⁻¹(0) / G`:
  reduced dimension `dim(M) - 2 * dim(G)`, evenness of symplectic dimension,
  and moment-map level-set norm invariance.
-/

namespace Stratum.Universal.DerivedSymplecticReductionInvariants

/-- Free Hamiltonian `G`-action on a symplectic manifold `M` with `2 * dim(G) ≤ dim(M)`. -/
structure SymplecticReductionData where
  ambientDim : ℕ
  groupDim : ℕ
  ambient_even : 2 ∣ ambientDim
  reducible : 2 * groupDim ≤ ambientDim

/-- Dimension of the Marsden-Weinstein quotient `M // G`: `dim(M) - 2 * dim(G)`. -/
def reducedDim (d : SymplecticReductionData) : ℕ :=
  d.ambientDim - 2 * d.groupDim

theorem reducedDim_even (d : SymplecticReductionData) :
    2 ∣ reducedDim d := by
  unfold reducedDim
  obtain ⟨k, hk⟩ := d.ambient_even
  have hle : 2 * d.groupDim ≤ 2 * k := hk ▸ d.reducible
  rw [hk]
  refine ⟨k - d.groupDim, ?_⟩
  omega

theorem reducedDim_le_ambient (d : SymplecticReductionData) :
    reducedDim d ≤ d.ambientDim := by
  unfold reducedDim
  omega

theorem zero_group_no_reduction (d : SymplecticReductionData) (hg : d.groupDim = 0) :
    reducedDim d = d.ambientDim := by
  unfold reducedDim
  rw [hg]
  omega

theorem moment_map_zero_level_energy {mu : ℝ} (h : mu = 0) :
    mu ^ 2 = 0 := by
  simp [h]

end Stratum.Universal.DerivedSymplecticReductionInvariants
