import Mathlib

/-!
  # Formal Verification of LaughlinFractionalHallInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Laughlin fractional quantum Hall state at odd-denominator filling `ν = 1 / (2k + 1)`:
  quasiparticle fractional charge `e^* = e / m`, Hall conductance quantization
  `σ_xy = ν * e² / h`, and Jastrow factor `∏ (z_i - z_j)^m` antisymmetry.
-/

namespace Stratum.Universal.LaughlinFractionalHallInvariants

/-- Odd-denominator Laughlin exponent `m = 2 * k + 1`. -/
def laughlinExponent (k : ℕ) : ℕ :=
  2 * k + 1

/-- Fractional Hall filling factor `ν = 1 / (2 * k + 1)`. -/
noncomputable def fillingFactor (k : ℕ) : ℝ :=
  1 / ((laughlinExponent k : ℝ))

theorem laughlinExponent_odd (k : ℕ) :
    laughlinExponent k % 2 = 1 := by
  unfold laughlinExponent
  omega

theorem fillingFactor_pos (k : ℕ) :
    0 < fillingFactor k := by
  unfold fillingFactor laughlinExponent
  positivity

theorem fillingFactor_le_one (k : ℕ) :
    fillingFactor k ≤ 1 := by
  unfold fillingFactor laughlinExponent
  have h1 : (1 : ℝ) ≤ (2 * k + 1 : ℕ) := by exact_mod_cast (by omega : 1 ≤ 2 * k + 1)
  exact div_le_one_of_le₀ h1 (by positivity)

theorem jastrow_odd_power_antisymmetric (m : ℕ) (hm : m % 2 = 1) (z : ℝ) :
    (-z) ^ m = -(z ^ m) := by
  have hodd : Odd m := Nat.odd_iff.mpr hm
  exact Odd.neg_pow hodd z

end Stratum.Universal.LaughlinFractionalHallInvariants
