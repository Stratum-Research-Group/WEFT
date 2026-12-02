import Mathlib

/-!
  # Formal Verification of DerivedNoncommutativeKVDedupInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of KV-cache block deduplication:
  unique-hash cardinality bounds, deduplicated byte footprint savings,
  full collapse of identical blocks to 1 page, and non-emptiness.
-/

namespace Stratum.Universal.DerivedNoncommutativeKVDedupInvariants

/-- Set of unique content hashes across `n` logical KV blocks. -/
def uniqueHashes {n : ℕ} (blocks : Fin n → ℕ) : Finset ℕ :=
  Finset.univ.image blocks

/-- Number of distinct physical KV blocks after deduplication. -/
def dedupBlockCount {n : ℕ} (blocks : Fin n → ℕ) : ℕ :=
  (uniqueHashes blocks).card

/-- Deduplicated physical byte footprint for fixed `pageBytes`. -/
def dedupByteFootprint {n : ℕ} (pageBytes : ℕ) (blocks : Fin n → ℕ) : ℕ :=
  dedupBlockCount blocks * pageBytes

/-- Deduplicated block count never exceeds the raw logical block count `n`. -/
theorem dedupBlockCount_le_raw {n : ℕ} (blocks : Fin n → ℕ) :
    dedupBlockCount blocks ≤ n := by
  unfold dedupBlockCount uniqueHashes
  calc
    (Finset.univ.image blocks).card
        ≤ (Finset.univ : Finset (Fin n)).card := Finset.card_image_le
    _ = n := Finset.card_fin n

/-- Deduplicated byte footprint never exceeds raw footprint `n * pageBytes`. -/
theorem dedupByteFootprint_le_raw {n : ℕ} (pageBytes : ℕ) (blocks : Fin n → ℕ) :
    dedupByteFootprint pageBytes blocks ≤ n * pageBytes := by
  unfold dedupByteFootprint
  exact Nat.mul_le_mul_right pageBytes (dedupBlockCount_le_raw blocks)

/-- When all `n > 0` logical blocks share the same hash `h`, deduplication collapses to `1` block. -/
theorem dedupBlockCount_const {n : ℕ} (hn : 0 < n) (h : ℕ) :
    dedupBlockCount (fun _ : Fin n => h) = 1 := by
  unfold dedupBlockCount uniqueHashes
  have : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  rw [Finset.image_const Finset.univ_nonempty, Finset.card_singleton]

/-- Any non-empty sequence of `n > 0` blocks deduplicates to at least `1` block. -/
theorem dedupBlockCount_pos {n : ℕ} (hn : 0 < n) (blocks : Fin n → ℕ) :
    0 < dedupBlockCount blocks := by
  unfold dedupBlockCount uniqueHashes
  have : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  exact Finset.card_pos.mpr (Finset.univ_nonempty.image blocks)

end Stratum.Universal.DerivedNoncommutativeKVDedupInvariants
