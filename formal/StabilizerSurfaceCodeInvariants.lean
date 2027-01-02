import Mathlib

/-!
  # Formal Verification of StabilizerSurfaceCodeInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Rotated planar surface code `[[d², 1, d]]`:
  physical qubit count `d²`, stabilizer generator count `d² - 1`
  encoding `1` logical qubit, and logical error suppression `(p / p_th)^{(d+1)/2}`.
-/

namespace Stratum.Universal.StabilizerSurfaceCodeInvariants

/-- Rotated planar surface code physical data qubits `d^2` for odd distance `d ≥ 3`. -/
def surfaceCodeDataQubits (d : ℕ) : ℕ :=
  d ^ 2

/-- Independent stabilizer generators `d^2 - 1` leaving `k = 1` logical qubit. -/
def stabilizerGenerators (d : ℕ) : ℕ :=
  d ^ 2 - 1

/-- Below-threshold logical error scaling `(p / p_th) ^ ((d + 1) / 2)`. -/
noncomputable def logicalErrorRate (p pThresh : ℝ) (d : ℕ) : ℝ :=
  (p / pThresh) ^ ((d + 1) / 2)

theorem rotated_surface_code_encodes_one_logical {d : ℕ} (hd : 1 ≤ d) :
    surfaceCodeDataQubits d - stabilizerGenerators d = 1 := by
  unfold surfaceCodeDataQubits stabilizerGenerators
  have h1 : 1 ≤ d ^ 2 := Nat.one_le_pow 2 d hd
  omega

theorem logicalErrorRate_nonneg {p pThresh : ℝ} (hp : 0 ≤ p) (ht : 0 < pThresh) (d : ℕ) :
    0 ≤ logicalErrorRate p pThresh d := by
  unfold logicalErrorRate
  exact pow_nonneg (div_nonneg hp (le_of_lt ht)) _

theorem below_threshold_distance_suppresses_error {p pThresh : ℝ}
    (hp : 0 ≤ p) (ht : 0 < pThresh) (hsub : p ≤ pThresh) {d₁ d₂ : ℕ} (hd : d₁ ≤ d₂) :
    logicalErrorRate p pThresh d₂ ≤ logicalErrorRate p pThresh d₁ := by
  unfold logicalErrorRate
  have h0 : 0 ≤ p / pThresh := div_nonneg hp (le_of_lt ht)
  have h1 : p / pThresh ≤ 1 := (div_le_one ht).mpr hsub
  exact pow_le_pow_of_le_one h0 h1 (Nat.div_le_div_right (by omega))

theorem distance_three_nine_qubits :
    surfaceCodeDataQubits 3 = 9 := by
  unfold surfaceCodeDataQubits
  norm_num

end Stratum.Universal.StabilizerSurfaceCodeInvariants
