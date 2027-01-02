import Mathlib

/-!
  # Formal Verification of TropicalSemiringInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of the max-plus tropical semiring `(ℝ, max, +)`:
  idempotence, commutativity, associativity of `⊕ = max`, and exact left/right
  distributivity of `⊗ = +` over `⊕ = max`.
-/

namespace Stratum.Universal.TropicalSemiringInvariants

/-- Tropical addition `a ⊕ b = max a b`. -/
def tropAdd (a b : ℝ) : ℝ :=
  max a b

/-- Tropical multiplication `a ⊗ b = a + b`. -/
def tropMul (a b : ℝ) : ℝ :=
  a + b

/-- Tropical addition is idempotent: `a ⊕ a = a`. -/
theorem tropAdd_idem (a : ℝ) :
    tropAdd a a = a :=
  max_self a

/-- Tropical addition is commutative: `a ⊕ b = b ⊕ a`. -/
theorem tropAdd_comm (a b : ℝ) :
    tropAdd a b = tropAdd b a :=
  max_comm a b

/-- Tropical addition is associative: `(a ⊕ b) ⊕ c = a ⊕ (b ⊕ c)`. -/
theorem tropAdd_assoc (a b c : ℝ) :
    tropAdd (tropAdd a b) c = tropAdd a (tropAdd b c) :=
  max_assoc a b c

/-- Tropical left distributivity: `a ⊗ (b ⊕ c) = (a ⊗ b) ⊕ (a ⊗ c)`. -/
theorem tropMul_distrib_left (a b c : ℝ) :
    tropMul a (tropAdd b c) = tropAdd (tropMul a b) (tropMul a c) := by
  unfold tropMul tropAdd
  exact add_max a b c

/-- Tropical right distributivity: `(a ⊕ b) ⊗ c = (a ⊗ c) ⊕ (b ⊗ c)`. -/
theorem tropMul_distrib_right (a b c : ℝ) :
    tropMul (tropAdd a b) c = tropAdd (tropMul a c) (tropMul b c) := by
  unfold tropMul tropAdd
  exact max_add a b c

end Stratum.Universal.TropicalSemiringInvariants
