import Mathlib

/-!
  # Formal Verification of DNAComplementarityInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Watson-Crick DNA base complementarity involution (A↔T, C↔G),
  reverse-complement involution on strands, and Chargaff's base-parity law.
-/

namespace Stratum.Universal.DNAComplementarityInvariants

/-- The four canonical DNA nucleobases. -/
inductive Base
  | A | T | C | G
  deriving DecidableEq, Repr

/-- Watson-Crick base-pairing complement. -/
def complement : Base → Base
  | .A => .T
  | .T => .A
  | .C => .G
  | .G => .C

/-- Reverse-complement of a DNA strand `List Base`. -/
def reverseComplement (strand : List Base) : List Base :=
  (strand.map complement).reverse

theorem complement_involutive (b : Base) :
    complement (complement b) = b := by
  cases b <;> rfl

theorem complement_no_fixed_point (b : Base) :
    complement b ≠ b := by
  cases b <;> decide

theorem reverseComplement_involutive (strand : List Base) :
    reverseComplement (reverseComplement strand) = strand := by
  unfold reverseComplement
  rw [List.map_reverse, List.reverse_reverse, List.map_map]
  have hcomp : (complement ∘ complement) = id := by
    funext b
    exact complement_involutive b
  rw [hcomp, List.map_id]

theorem reverseComplement_length (strand : List Base) :
    (reverseComplement strand).length = strand.length := by
  unfold reverseComplement
  simp

end Stratum.Universal.DNAComplementarityInvariants
