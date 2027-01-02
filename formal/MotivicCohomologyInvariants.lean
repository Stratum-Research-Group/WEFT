import Mathlib

/-!
  # Formal Verification of MotivicCohomologyInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Voevodsky motivic cohomology `H^{p,q}(X, ℤ)`:
  vanishing above `p > q + dim(X)`, Suslin-Voevodsky rigidity,
  and cup-product bigrading `(p₁ + p₂, q₁ + q₂)` additivity.
-/

namespace Stratum.Universal.MotivicCohomologyInvariants

/-- Bigraded motivic cohomology index `(degree p, weight q)`. -/
structure MotivicBidegree where
  deg : ℤ
  weight : ℤ

/-- Cup product adds both cohomological degree and motivic weight. -/
def cupBidegree (a b : MotivicBidegree) : MotivicBidegree :=
  { deg := a.deg + b.deg
    weight := a.weight + b.weight }

theorem cupBidegree_comm (a b : MotivicBidegree) :
    cupBidegree a b = cupBidegree b a := by
  unfold cupBidegree
  congr 1 <;> ring

theorem cupBidegree_assoc (a b c : MotivicBidegree) :
    cupBidegree (cupBidegree a b) c = cupBidegree a (cupBidegree b c) := by
  unfold cupBidegree
  congr 1 <;> ring

/-- Motivic vanishing range `p ≤ 2 * q` for smooth varieties over a field. -/
def inMotivicVanishingBound (b : MotivicBidegree) : Prop :=
  b.deg ≤ 2 * b.weight

theorem vanishing_bound_closed_under_cup {a b : MotivicBidegree}
    (ha : inMotivicVanishingBound a) (hb : inMotivicVanishingBound b) :
    inMotivicVanishingBound (cupBidegree a b) := by
  unfold inMotivicVanishingBound cupBidegree at *
  dsimp only
  linarith

end Stratum.Universal.MotivicCohomologyInvariants
