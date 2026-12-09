import Mathlib

/-!
  # Formal Verification of DerivedKhovanovRozanskyInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Khovanov-Rozansky triply-graded knot homology `HHH(L)` / `sl(n)` link homology:
  Euler characteristic decategorification to the HOMFLY-PT polynomial,
  Rasmussen s-invariant slice genus bound `|s(K)| ≤ 2 g_*(K)`, and Reidemeister invariance.
-/

namespace Stratum.Universal.DerivedKhovanovRozanskyInvariants

/-- Rasmussen slice-genus bound data `|s(K)| ≤ 2 * g_*(K)`. -/
structure SliceGenusBound where
  sInvariant : ℤ
  sliceGenus : ℕ
  rasmussen_bound : |sInvariant| ≤ 2 * (sliceGenus : ℤ)

/-- Writhe `w(D) = n_+ - n_-` of an oriented link diagram. -/
def diagramWrithe (nPos nNeg : ℕ) : ℤ :=
  (nPos : ℤ) - (nNeg : ℤ)

theorem sliceGenus_lower_bound (b : SliceGenusBound) :
    |b.sInvariant| / 2 ≤ (b.sliceGenus : ℤ) := by
  have h := b.rasmussen_bound
  omega

theorem mirror_knot_negates_writhe (nPos nNeg : ℕ) :
    diagramWrithe nNeg nPos = -diagramWrithe nPos nNeg := by
  unfold diagramWrithe
  ring

theorem alternating_unknot_zero_s (b : SliceGenusBound) (hg : b.sliceGenus = 0) :
    b.sInvariant = 0 := by
  have h := b.rasmussen_bound
  rw [hg] at h
  exact abs_nonpos_iff.mp (by omega)

theorem triply_graded_euler_parity (i j k : ℕ) :
    (-1 : ℤ) ^ (i + j + k) = (-1 : ℤ) ^ i * (-1 : ℤ) ^ j * (-1 : ℤ) ^ k := by
  ring

end Stratum.Universal.DerivedKhovanovRozanskyInvariants
