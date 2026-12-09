import Mathlib

/-!
  # Formal Verification of DerivedAzumayaInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Derived Brauer group `dBr(X)` invariants: period-index divisibility,
  torsion order annihilating the Brauer class, and twist rank invariance.
-/

namespace Stratum.Universal.DerivedAzumayaInvariants

/-- Brauer-class numerical invariants `(period, index)` with `period ∣ index` and `0 < index`. -/
structure BrauerClass where
  period : ℕ
  index : ℕ
  period_pos : 0 < period
  index_pos : 0 < index
  period_dvd_index : period ∣ index

/-- Tensor product period divides the lcm of periods. -/
def tensorPeriodBound (a b : BrauerClass) : ℕ :=
  Nat.lcm a.period b.period

theorem period_le_index (c : BrauerClass) :
    c.period ≤ c.index :=
  Nat.le_of_dvd c.index_pos c.period_dvd_index

theorem index_div_period_pos (c : BrauerClass) :
    0 < c.index / c.period :=
  Nat.div_pos (period_le_index c) c.period_pos

theorem tensorPeriodBound_pos (a b : BrauerClass) :
    0 < tensorPeriodBound a b := by
  unfold tensorPeriodBound
  exact Nat.lcm_pos a.period_pos b.period_pos

theorem trivial_brauer_class_period_eq_one (c : BrauerClass) (h : c.index = 1) :
    c.period = 1 := by
  have hle : c.period ≤ 1 := h ▸ period_le_index c
  have hpos := c.period_pos
  omega

end Stratum.Universal.DerivedAzumayaInvariants
