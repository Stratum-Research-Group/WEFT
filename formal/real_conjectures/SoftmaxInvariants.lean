-- WEFT:PROTECTED (genuine Mathlib module; do not overwrite)
import Mathlib

/-!
  # Formal Verification of Safe Softmax Numerical & Simplex Invariants
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  This module proves exact analytical invariants for log-sum-exp stabilized Softmax
  used across FlashAttention tiles over `Fin (n + 1) → ℝ`:
  1. `partition_pos`: Strict positivity of the exponential partition sum `Z(z) > 0`.
  2. `softmax_pos`: Strict positivity of every attention probability weight.
  3. `softmax_sum_eq_one`: Exact simplex conservation `∑_i softmax(z)_i = 1`.
  4. `softmax_shift_invariant`: Exact shift invariance under `z ↦ z + c` (justifying max-subtraction overflow safety).

  All theorems are kernel-checked with 0 sorry and 0 custom axioms (`#print axioms` ⊆ `{propext, Classical.choice, Quot.sound}`).
-/

namespace Weft.Softmax

/-- Exponential partition function over a non-empty `n + 1`-element attention row. -/
noncomputable def partition {n : ℕ} (z : Fin (n + 1) → ℝ) : ℝ :=
  ∑ j : Fin (n + 1), Real.exp (z j)

/-- Exact normalized Softmax attention probability. -/
noncomputable def softmax {n : ℕ} (z : Fin (n + 1) → ℝ) (i : Fin (n + 1)) : ℝ :=
  Real.exp (z i) / partition z

/-- Strict positivity of the partition denominator on non-empty attention vectors. -/
theorem partition_pos {n : ℕ} (z : Fin (n + 1) → ℝ) :
    0 < partition z := by
  unfold partition
  refine Finset.sum_pos (fun j _ => Real.exp_pos (z j)) Finset.univ_nonempty

/-- Strict positivity of every Softmax attention weight. -/
theorem softmax_pos {n : ℕ} (z : Fin (n + 1) → ℝ) (i : Fin (n + 1)) :
    0 < softmax z i := by
  unfold softmax
  exact div_pos (Real.exp_pos (z i)) (partition_pos z)

/-- Exact simplex normalization: Softmax weights sum identically to `1`. -/
theorem softmax_sum_eq_one {n : ℕ} (z : Fin (n + 1) → ℝ) :
    ∑ i : Fin (n + 1), softmax z i = 1 := by
  unfold softmax
  rw [← Finset.sum_div]
  have hz : partition z ≠ 0 := ne_of_gt (partition_pos z)
  change partition z / partition z = 1
  exact div_self hz

/-- Safe-Softmax overflow protection theorem: shifting every logit by a constant `c`
    (such as `c = -max_j z_j`) leaves every Softmax output mathematically identical. -/
theorem softmax_shift_invariant {n : ℕ} (z : Fin (n + 1) → ℝ) (c : ℝ) (i : Fin (n + 1)) :
    softmax (fun j => z j + c) i = softmax z i := by
  unfold softmax partition
  have h_num : Real.exp (z i + c) = Real.exp (z i) * Real.exp c := Real.exp_add (z i) c
  have h_den : (∑ j : Fin (n + 1), Real.exp (z j + c)) =
      (∑ j : Fin (n + 1), Real.exp (z j)) * Real.exp c := by
    simp_rw [Real.exp_add, ← Finset.sum_mul]
  rw [h_num, h_den]
  have hec : Real.exp c ≠ 0 := ne_of_gt (Real.exp_pos c)
  have hpart : (∑ j : Fin (n + 1), Real.exp (z j)) ≠ 0 := ne_of_gt (partition_pos z)
  field_simp [hec, hpart]

end Weft.Softmax
