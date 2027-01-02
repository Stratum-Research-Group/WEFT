import Mathlib

/-!
  # Formal Verification of PolyhedralCacheObliviousInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of polyhedral cache-oblivious loop tiling:
  ceiling tile-count coverage (`total ≤ ceil(total / tile) * tile`), zero-extent
  base case, positive working-set footprint, and SRAM capacity bounds.
-/

namespace Stratum.Universal.PolyhedralCacheObliviousInvariants

/-- 2D polyhedral loop-nest and tile dimensions. -/
structure TileIterationSpace where
  dimM : ℕ
  dimN : ℕ
  tileM : ℕ
  tileN : ℕ
  h_tm : 0 < tileM
  h_tn : 0 < tileN

/-- Ceiling number of tiles of width `tile` needed to cover `total` iterations. -/
def numTiles1D (total tile : ℕ) : ℕ :=
  (total + tile - 1) / tile

/-- Total number of 2D tiles covering `dimM × dimN`. -/
def totalTileCount (sp : TileIterationSpace) : ℕ :=
  numTiles1D sp.dimM sp.tileM * numTiles1D sp.dimN sp.tileN

/-- Working-set element count of a single `tileM × tileN` tile. -/
def tileWorkingSet (sp : TileIterationSpace) : ℕ :=
  sp.tileM * sp.tileN

/-- Covering property: `numTiles1D total tile * tile` always covers `[0, total)`. -/
theorem numTiles1D_covers (total tile : ℕ) (ht : 0 < tile) :
    total ≤ numTiles1D total tile * tile := by
  unfold numTiles1D
  cases total with
  | zero => simp
  | succ m =>
    have h_eq : m + 1 + tile - 1 = m + tile := by omega
    rw [h_eq]
    have h_mod : (m + tile) % tile < tile := Nat.mod_lt _ ht
    have h_div := Nat.div_add_mod (m + tile) tile
    rw [Nat.mul_comm] at h_div
    omega

/-- Zero-length iteration space requires zero tiles. -/
theorem numTiles1D_zero (tile : ℕ) (ht : 0 < tile) :
    numTiles1D 0 tile = 0 := by
  unfold numTiles1D
  simp only [Nat.zero_add]
  exact Nat.div_eq_of_lt (by omega)

/-- Every valid tile configuration has a strictly positive working-set footprint. -/
theorem tileWorkingSet_pos (sp : TileIterationSpace) :
    0 < tileWorkingSet sp :=
  Nat.mul_pos sp.h_tm sp.h_tn

/-- Tile working-set size fits within SRAM bounds `sramM * sramN` whenever `tileM ≤ sramM` and `tileN ≤ sramN`. -/
theorem tileWorkingSet_fits_sram (sp : TileIterationSpace) (sramM sramN : ℕ)
    (hm : sp.tileM ≤ sramM) (hn : sp.tileN ≤ sramN) :
    tileWorkingSet sp ≤ sramM * sramN :=
  Nat.mul_le_mul hm hn

end Stratum.Universal.PolyhedralCacheObliviousInvariants
