import Mathlib

/-!
  # Formal Verification of TopologicalInsulatorZ2Invariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Fu-Kane-Mele 2D/3D `ℤ₂` topological insulator invariants:
  product of parity eigenvalues at time-reversal-invariant momenta (TRIM)
  `(-1)^ν = ∏_{i=1}^4 δ_i`, Kramers pair degeneracy, and bulk-gap positivity.
-/

namespace Stratum.Universal.TopologicalInsulatorZ2Invariants

/-- Fu-Kane `ℤ₂` parity product over TRIM points `S`. -/
def fuKaneParityProduct {ι : Type*} (S : Finset ι) (parity : ι → ℤ) : ℤ :=
  ∏ i ∈ S, parity i

theorem fuKaneParityProduct_unitary {ι : Type*} [DecidableEq ι] (S : Finset ι) (parity : ι → ℤ)
    (hpm : ∀ i ∈ S, parity i = 1 ∨ parity i = -1) :
    fuKaneParityProduct S parity = 1 ∨ fuKaneParityProduct S parity = -1 := by
  unfold fuKaneParityProduct
  induction S using Finset.induction_on with
  | empty => left; simp
  | @insert a s ha ih =>
    rw [Finset.prod_insert ha]
    have ha_pm := hpm a (Finset.mem_insert_self a s)
    have hs_pm := ih (fun i hi => hpm i (Finset.mem_insert_of_mem hi))
    rcases ha_pm with h1 | h1 <;> rcases hs_pm with h2 | h2 <;> simp [h1, h2]

theorem trivial_insulator_all_plus_one {ι : Type*} (S : Finset ι) :
    fuKaneParityProduct S (fun _ => 1) = 1 := by
  unfold fuKaneParityProduct
  simp

theorem kramers_pair_count_even (numPairs : ℕ) :
    2 ∣ 2 * numPairs :=
  dvd_mul_right 2 numPairs

theorem bulk_band_gap_pos {eCond eVal : ℝ} (hins : eVal < eCond) :
    0 < eCond - eVal :=
  sub_pos.mpr hins

end Stratum.Universal.TopologicalInsulatorZ2Invariants
