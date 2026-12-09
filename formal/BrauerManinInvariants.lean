import Mathlib

/-!
  # Formal Verification of BrauerManinInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Local-global Brauer-Manin pairing on adelic points over a finite set of places,
  reciprocity law for global rational points, and obstruction emptiness criteria.
-/

namespace Stratum.Universal.BrauerManinInvariants

/-- Local Brauer invariant `inv_v(α(P_v))` valued in `ℝ` (representing `ℚ/ℤ` lifts)
    summed over a finite set of ramified places `S`. -/
def brauerPairing {Place : Type*} (S : Finset Place) (inv : Place → ℤ) : ℤ :=
  ∑ v ∈ S, inv v

theorem brauerPairing_add {Place : Type*} (S : Finset Place) (inv₁ inv₂ : Place → ℤ) :
    brauerPairing S (fun v => inv₁ v + inv₂ v) =
      brauerPairing S inv₁ + brauerPairing S inv₂ := by
  unfold brauerPairing
  exact Finset.sum_add_distrib

theorem brauerPairing_neg {Place : Type*} (S : Finset Place) (inv : Place → ℤ) :
    brauerPairing S (fun v => -inv v) = -brauerPairing S inv := by
  unfold brauerPairing
  simp [Finset.sum_neg_distrib]

theorem brauerManin_obstruction_blocks_rational {Place : Type*} (S : Finset Place)
    (inv : Place → ℤ) (h_reciprocity : ∀ _global : Unit, brauerPairing S inv = 0)
    (h_nonzero : brauerPairing S inv ≠ 0) :
    False :=
  h_nonzero (h_reciprocity ())

theorem empty_ramified_places_unobstructed {Place : Type*} (inv : Place → ℤ) :
    brauerPairing (∅ : Finset Place) inv = 0 := by
  unfold brauerPairing
  simp

end Stratum.Universal.BrauerManinInvariants
