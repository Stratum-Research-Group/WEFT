import Mathlib

/-!
  # Formal Verification of CrossSequencePrefixHashingInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of cross-sequence KV-cache prefix sharing:
  longest common prefix length reflexivity, symmetry, length bounds, and
  deduplicated KV-cache slot savings.
-/

namespace Stratum.Universal.CrossSequencePrefixHashingInvariants

/-- Length of the longest common prefix of two token sequences. -/
def sharedPrefixLen : List ℕ → List ℕ → ℕ
  | x :: xs, y :: ys => if x = y then 1 + sharedPrefixLen xs ys else 0
  | _, _ => 0

/-- Net KV-cache slots stored across two sequences sharing `shared` prefix tokens. -/
def kvReuseSavings (totalA totalB shared : ℕ) : ℕ :=
  totalA + totalB - shared

/-- Every token sequence shares its full length with itself. -/
theorem sharedPrefixLen_self (xs : List ℕ) :
    sharedPrefixLen xs xs = xs.length := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp [sharedPrefixLen, ih, Nat.add_comm]

/-- Shared prefix length is symmetric in the two token sequences. -/
theorem sharedPrefixLen_comm (xs ys : List ℕ) :
    sharedPrefixLen xs ys = sharedPrefixLen ys xs := by
  induction xs generalizing ys with
  | nil =>
    cases ys <;> rfl
  | cons x xs ih =>
    cases ys with
    | nil => rfl
    | cons y ys =>
      unfold sharedPrefixLen
      by_cases h : x = y
      · subst h
        simp [ih ys]
      · have h' : y ≠ x := Ne.symm h
        simp [h, h']

/-- Shared prefix length never exceeds the first sequence's length. -/
theorem sharedPrefixLen_le_left (xs ys : List ℕ) :
    sharedPrefixLen xs ys ≤ xs.length := by
  induction xs generalizing ys with
  | nil => simp [sharedPrefixLen]
  | cons x xs ih =>
    cases ys with
    | nil => simp [sharedPrefixLen]
    | cons y ys =>
      unfold sharedPrefixLen
      split_ifs
      · have h_ih := ih ys
        simp only [List.length_cons]
        omega
      · simp

/-- Shared prefix length never exceeds the second sequence's length. -/
theorem sharedPrefixLen_le_right (xs ys : List ℕ) :
    sharedPrefixLen xs ys ≤ ys.length := by
  rw [sharedPrefixLen_comm]
  exact sharedPrefixLen_le_left ys xs

/-- Prefix-shared KV storage never exceeds unshared storage `totalA + totalB`. -/
theorem kvReuseSavings_le_unshared (totalA totalB shared : ℕ) :
    kvReuseSavings totalA totalB shared ≤ totalA + totalB :=
  Nat.sub_le (totalA + totalB) shared

end Stratum.Universal.CrossSequencePrefixHashingInvariants
