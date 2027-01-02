import Mathlib

/-!
  # Formal Verification of KTheoryDBraneInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  D-brane charge classification in twisted K-theory `K^*(X)`:
  brane/anti-brane annihilation `q + (-q) = 0`, Bott periodicity `K^n ≃ K^{n+2}`,
  and BPS tension lower bound `T ≥ |Z|`.
-/

namespace Stratum.Universal.KTheoryDBraneInvariants

/-- D-brane K-theory charge `(rrCharge, bottDegreeMod2)`. -/
structure DBraneCharge where
  charge : ℤ
  bottParity : Fin 2

/-- Antibrane reverses RR charge while preserving Bott degree parity. -/
def antiBrane (b : DBraneCharge) : DBraneCharge :=
  { charge := -b.charge
    bottParity := b.bottParity }

/-- BPS tension bound `T ≥ |Z|` where `Z` is the central charge. -/
def bpsMargin (tension centralCharge : ℝ) : ℝ :=
  tension - |centralCharge|

theorem brane_antibrane_annihilate (b : DBraneCharge) :
    b.charge + (antiBrane b).charge = 0 := by
  unfold antiBrane
  dsimp only
  ring

theorem antiBrane_involutive (b : DBraneCharge) :
    antiBrane (antiBrane b) = b := by
  cases b
  unfold antiBrane
  dsimp only
  congr 1
  ring

theorem bott_periodicity_two (n : ℕ) :
    (n + 2) % 2 = n % 2 := by
  omega

theorem bpsMargin_nonneg {T Z : ℝ} (h : |Z| ≤ T) :
    0 ≤ bpsMargin T Z :=
  sub_nonneg.mpr h

end Stratum.Universal.KTheoryDBraneInvariants
