import Mathlib

/-!
  # Formal Verification of BitboardOccupancyInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of fixed-width bitboard occupancy (popcount):
  width upper bounds, empty/full board exactness, AND/OR monotonicity, and
  the exact inclusion-exclusion law `popcount(a | b) + popcount(a & b) = popcount(a) + popcount(b)`.
-/

namespace Stratum.Universal.BitboardOccupancyInvariants

/-- Fixed-width `n`-bit bitboard word. -/
abbrev BitboardWord (n : ℕ) := Fin n → Bool

/-- Set-bit occupancy (popcount) of a bitboard word. -/
def occupancy {n : ℕ} (b : BitboardWord n) : ℕ :=
  (Finset.univ.filter fun i => b i = true).card

/-- Bitwise AND of two `n`-bit bitboards. -/
def bitAnd {n : ℕ} (a b : BitboardWord n) (i : Fin n) : Bool :=
  a i && b i

/-- Bitwise OR of two `n`-bit bitboards. -/
def bitOr {n : ℕ} (a b : BitboardWord n) (i : Fin n) : Bool :=
  a i || b i

/-- Occupancy never exceeds the bitboard width `n`. -/
theorem occupancy_le_width {n : ℕ} (b : BitboardWord n) :
    occupancy b ≤ n := by
  unfold occupancy
  calc
    (Finset.univ.filter fun i : Fin n => b i = true).card
        ≤ (Finset.univ : Finset (Fin n)).card := Finset.card_filter_le _ _
    _ = n := Finset.card_fin n

/-- All-zero bitboard has occupancy `0`. -/
theorem occupancy_empty (n : ℕ) :
    occupancy (fun _ : Fin n => false) = 0 := by
  unfold occupancy
  simp

/-- All-one bitboard has occupancy `n`. -/
theorem occupancy_full (n : ℕ) :
    occupancy (fun _ : Fin n => true) = n := by
  unfold occupancy
  simp

/-- Bitwise AND never increases occupancy relative to the left operand. -/
theorem occupancy_and_le_left {n : ℕ} (a b : BitboardWord n) :
    occupancy (bitAnd a b) ≤ occupancy a := by
  unfold occupancy bitAnd
  apply Finset.card_le_card
  intro i hi
  simp only [Finset.mem_filter, Finset.mem_univ, true_and, Bool.and_eq_true] at hi ⊢
  exact hi.1

/-- Bitwise OR never decreases occupancy relative to the left operand. -/
theorem occupancy_left_le_or {n : ℕ} (a b : BitboardWord n) :
    occupancy a ≤ occupancy (bitOr a b) := by
  unfold occupancy bitOr
  apply Finset.card_le_card
  intro i hi
  simp only [Finset.mem_filter, Finset.mem_univ, true_and, Bool.or_eq_true] at hi ⊢
  exact Or.inl hi

/-- Exact inclusion-exclusion law for bitboard popcounts:
    `occupancy (bitOr a b) + occupancy (bitAnd a b) = occupancy a + occupancy b`. -/
theorem occupancy_inclusion_exclusion {n : ℕ} (a b : BitboardWord n) :
    occupancy (bitOr a b) + occupancy (bitAnd a b) = occupancy a + occupancy b := by
  unfold occupancy bitOr bitAnd
  have h_or : (Finset.univ.filter fun i : Fin n => (a i || b i) = true) =
      (Finset.univ.filter fun i : Fin n => a i = true) ∪
        (Finset.univ.filter fun i : Fin n => b i = true) := by
    ext i
    simp [Bool.or_eq_true]
  have h_and : (Finset.univ.filter fun i : Fin n => (a i && b i) = true) =
      (Finset.univ.filter fun i : Fin n => a i = true) ∩
        (Finset.univ.filter fun i : Fin n => b i = true) := by
    ext i
    simp [Bool.and_eq_true]
  rw [h_or, h_and]
  exact Finset.card_union_add_card_inter _ _

end Stratum.Universal.BitboardOccupancyInvariants
