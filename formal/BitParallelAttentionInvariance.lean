import Mathlib

/-!
  # Formal Verification of BitParallelAttentionInvariance (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of bit-parallel popcount attention:
  exact equivalence between dual-bitplane `(popcount(q & pos) - popcount(q & neg))`
  and scalar ternary dot product, range bounds `[-n, n]`, and zero-query annihilation.
-/

namespace Stratum.Universal.BitParallelAttentionInvariance

/-- Dual-bitplane representation of a ternary key/weight vector in `{-1, 0, 1}^n`. -/
structure BitPlanePair (n : ℕ) where
  pos : Fin n → Bool
  neg : Fin n → Bool

/-- Hardware popcount over a Boolean mask of width `n`. -/
def popcountBool {n : ℕ} (b : Fin n → Bool) : ℕ :=
  (Finset.univ.filter fun i => b i = true).card

/-- Bit-parallel Q·K dot product computed via two bitwise AND + popcount operations. -/
def bitParallelDot {n : ℕ} (q : Fin n → Bool) (k : BitPlanePair n) : ℤ :=
  (popcountBool (fun i => q i && k.pos i) : ℤ) -
    (popcountBool (fun i => q i && k.neg i) : ℤ)

/-- Reference scalar ternary dot product over `Fin n`. -/
def scalarDot {n : ℕ} (q : Fin n → Bool) (k : BitPlanePair n) : ℤ :=
  ∑ i : Fin n, (if q i then (1 : ℤ) else 0) *
    ((if k.pos i then (1 : ℤ) else 0) - (if k.neg i then (1 : ℤ) else 0))

private lemma popcountBool_eq_sum {n : ℕ} (b : Fin n → Bool) :
    (popcountBool b : ℤ) = ∑ i : Fin n, if b i then (1 : ℤ) else 0 := by
  unfold popcountBool
  rw [Finset.card_filter]
  push_cast
  refine Finset.sum_congr rfl fun i _ => ?_
  cases b i <;> simp

/-- Bit-parallel popcount Q·K is algebraically identical to the scalar ternary dot product. -/
theorem bitParallelDot_eq_scalarDot {n : ℕ} (q : Fin n → Bool) (k : BitPlanePair n) :
    bitParallelDot q k = scalarDot q k := by
  unfold bitParallelDot scalarDot
  rw [popcountBool_eq_sum, popcountBool_eq_sum, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  cases q i <;> cases k.pos i <;> cases k.neg i <;> decide

/-- Bit-parallel dot product is always bounded in `[-n, n]`. -/
theorem bitParallelDot_bounded {n : ℕ} (q : Fin n → Bool) (k : BitPlanePair n) :
    -(n : ℤ) ≤ bitParallelDot q k ∧ bitParallelDot q k ≤ (n : ℤ) := by
  unfold bitParallelDot popcountBool
  have h1 : (Finset.univ.filter fun i : Fin n => (q i && k.pos i) = true).card ≤ n := by
    calc
      (Finset.univ.filter fun i : Fin n => (q i && k.pos i) = true).card
          ≤ (Finset.univ : Finset (Fin n)).card := Finset.card_filter_le _ _
      _ = n := Finset.card_fin n
  have h2 : (Finset.univ.filter fun i : Fin n => (q i && k.neg i) = true).card ≤ n := by
    calc
      (Finset.univ.filter fun i : Fin n => (q i && k.neg i) = true).card
          ≤ (Finset.univ : Finset (Fin n)).card := Finset.card_filter_le _ _
      _ = n := Finset.card_fin n
  have h1z : (popcountBool (fun i => q i && k.pos i) : ℤ) ≤ n := by
    unfold popcountBool
    exact_mod_cast h1
  have h2z : (popcountBool (fun i => q i && k.neg i) : ℤ) ≤ n := by
    unfold popcountBool
    exact_mod_cast h2
  change -(n : ℤ) ≤ (popcountBool (fun i => q i && k.pos i) : ℤ) -
      (popcountBool (fun i => q i && k.neg i) : ℤ) ∧
    (popcountBool (fun i => q i && k.pos i) : ℤ) -
      (popcountBool (fun i => q i && k.neg i) : ℤ) ≤ (n : ℤ)
  omega

/-- An all-false query mask yields exact zero bit-parallel dot product. -/
theorem bitParallelDot_zero_query {n : ℕ} (k : BitPlanePair n) :
    bitParallelDot (fun _ => false) k = 0 := by
  unfold bitParallelDot popcountBool
  simp

end Stratum.Universal.BitParallelAttentionInvariance
