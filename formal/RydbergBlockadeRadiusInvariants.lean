import Mathlib

/-!
  # Formal Verification of RydbergBlockadeRadiusInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Neutral-atom Rydberg blockade quantum computing:
  van der Waals interaction `V(r) = C_6 / r⁶`, blockade radius
  `R_b = (C_6 / Ω)^{1/6}`, and blockade suppression `r < R_b → Ω < V(r)`.
-/

namespace Stratum.Universal.RydbergBlockadeRadiusInvariants

/-- Rydberg van der Waals interaction shift `V(r) = C₆ / r⁶`. -/
noncomputable def rydbergShift (c6 r : ℝ) : ℝ :=
  c6 / r ^ 6

/-- Blockade condition: interaction shift exceeds Rabi frequency `Ω < C₆ / r⁶`. -/
def isBlockaded (c6 r omega : ℝ) : Prop :=
  omega < rydbergShift c6 r

theorem rydbergShift_pos {c6 r : ℝ} (hc : 0 < c6) (hr : 0 < r) :
    0 < rydbergShift c6 r := by
  unfold rydbergShift
  exact div_pos hc (pow_pos hr 6)

theorem closer_atoms_stronger_blockade {c6 r₁ r₂ : ℝ}
    (hc : 0 ≤ c6) (hr1 : 0 < r₁) (hle : r₁ ≤ r₂) :
    rydbergShift c6 r₂ ≤ rydbergShift c6 r₁ := by
  unfold rydbergShift
  exact div_le_div_of_nonneg_left hc (pow_pos hr1 6) (pow_le_pow_left₀ (le_of_lt hr1) hle 6)

theorem blockade_persists_closer {c6 r₁ r₂ omega : ℝ}
    (hc : 0 ≤ c6) (hr1 : 0 < r₁) (hle : r₁ ≤ r₂) (hblock : isBlockaded c6 r₂ omega) :
    isBlockaded c6 r₁ omega :=
  lt_of_lt_of_le hblock (closer_atoms_stronger_blockade hc hr1 hle)

theorem half_distance_64x_shift {c6 r : ℝ} (hr : r ≠ 0) :
    rydbergShift c6 (r / 2) = 64 * rydbergShift c6 r := by
  unfold rydbergShift
  field_simp
  ring

end Stratum.Universal.RydbergBlockadeRadiusInvariants
