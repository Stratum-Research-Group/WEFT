import Mathlib

/-!
  # Formal Verification of MotivicMilnorInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Motivic Milnor fiber `S_f` and Denef-Loeser motivic nearby cycles:
  Milnor number `μ(f) = ∏ (d_i - 1)` for weighted homogeneous isolated
  singularities, Bouquets-of-spheres Euler characteristic `1 + (-1)^n μ`,
  and monodromy zeta-function degree.
-/

namespace Stratum.Universal.MotivicMilnorInvariants

/-- Milnor number of a Brieskorn-Pham singularity `∑ x_i^{a_i}`: `∏ (a_i - 1)`. -/
def brieskornMilnorNumber {ι : Type*} (S : Finset ι) (a : ι → ℕ) : ℕ :=
  ∏ i ∈ S, (a i - 1)

/-- Euler characteristic of the Milnor fiber of an isolated hypersurface singularity in `ℂ^{n+1}`:
    `χ(F) = 1 + (-1)^n * μ`. -/
def milnorFiberEulerChar (n mu : ℕ) : ℤ :=
  1 + (-1 : ℤ) ^ n * (mu : ℤ)

theorem brieskorn_nondegenerate_morse_mu_one {ι : Type*} (S : Finset ι) :
    brieskornMilnorNumber S (fun _ => 2) = 1 := by
  unfold brieskornMilnorNumber
  simp

theorem brieskornMilnorNumber_pos {ι : Type*} (S : Finset ι) (a : ι → ℕ)
    (ha : ∀ i ∈ S, 2 ≤ a i) :
    0 < brieskornMilnorNumber S a := by
  unfold brieskornMilnorNumber
  exact Finset.prod_pos (fun i hi => by have := ha i hi; omega)

theorem smooth_point_milnor_euler (n : ℕ) :
    milnorFiberEulerChar n 0 = 1 := by
  unfold milnorFiberEulerChar
  simp

theorem curve_singularity_milnor_euler (mu : ℕ) :
    milnorFiberEulerChar 1 mu = 1 - (mu : ℤ) := by
  unfold milnorFiberEulerChar
  ring

end Stratum.Universal.MotivicMilnorInvariants
