-- WEFT:PROTECTED (genuine Mathlib module; do not overwrite)
import Mathlib

/-!
  # Formal Verification of XNOR-Popcount GEMV Bitboard Equivalence
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  This module proves the exact algebraic identity linking bipolar {-1, +1} dot products
  to integer `XNOR` + `popcount` hardware instructions over `Fin n → Bool`:
  1. `bipolar_mul_eq_two_xnor_sub_one`: Exact bitwise product formula.
  2. `popcount_gemv_exact`: Exact `n`-element dot product equivalence `∑ a_i b_i = 2 * popcount(a XNOR b) - n`.
  3. `popcount_gemv_cauchy_bound`: Absolute boundedness `|∑ a_i b_i| ≤ n`.

  All theorems are kernel-checked with 0 sorry and 0 custom axioms (`#print axioms` ⊆ `{propext, Classical.choice, Quot.sound}`).
-/

namespace Weft.PopcountGemv

/-- Map packed boolean bit (`true`/`false`) to bipolar weight (`+1`/`-1`). -/
def bipolar (b : Bool) : ℝ := if b then 1 else -1

/-- Hardware XNOR bit equivalence (`1` iff both bits match). -/
def xnor_bit (a b : Bool) : Bool := (a == b)

/-- Indicator bit `{0, 1}` in `ℝ` counted by `popcount`. -/
def bit01 (b : Bool) : ℝ := if b then 1 else 0

/-- Bitwise identity: `bipolar a * bipolar b = 2 * bit01 (xnor_bit a b) - 1`. -/
theorem bipolar_mul_eq_two_xnor_sub_one (a b : Bool) :
    bipolar a * bipolar b = 2 * bit01 (xnor_bit a b) - 1 := by
  cases a <;> cases b <;> norm_num [bipolar, xnor_bit, bit01]

/-- Exact SIMD XNOR-Popcount GEMV theorem over `n`-dimensional bipolar vectors. -/
theorem popcount_gemv_exact {n : ℕ} (a b : Fin n → Bool) :
    ∑ i : Fin n, bipolar (a i) * bipolar (b i) =
      2 * (∑ i : Fin n, bit01 (xnor_bit (a i) (b i))) - (n : ℝ) := by
  simp_rw [bipolar_mul_eq_two_xnor_sub_one, Finset.sum_sub_distrib, ← Finset.mul_sum]
  simp [Finset.sum_const, nsmul_eq_mul]

/-- Tight Cauchy-Schwarz / L1 bound on bipolar popcount GEMV outputs. -/
theorem popcount_gemv_cauchy_bound {n : ℕ} (a b : Fin n → Bool) :
    |∑ i : Fin n, bipolar (a i) * bipolar (b i)| ≤ (n : ℝ) := by
  have h_term : ∀ i : Fin n, |bipolar (a i) * bipolar (b i)| ≤ 1 := fun i => by
    cases a i <;> cases b i <;> norm_num [bipolar]
  calc |∑ i : Fin n, bipolar (a i) * bipolar (b i)|
      ≤ ∑ i : Fin n, |bipolar (a i) * bipolar (b i)| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i : Fin n, (1 : ℝ) := Finset.sum_le_sum (fun i _ => h_term i)
    _ = (n : ℝ) := by simp [Finset.sum_const, nsmul_eq_mul]

end Weft.PopcountGemv
