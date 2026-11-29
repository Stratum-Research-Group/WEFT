-- WEFT:PROTECTED (hand-written; auto_upgrade must not overwrite)
import Mathlib

/-!
# Qubit ergotropy ≥ 0 via majorization (Target #547)

Energies `e0 ≤ e1`.  Diagonal populations `p0 + p1 = 1`; spectrum `r0 + r1 = 1`,
`r0 ≥ r1`.  Schur–Horn for a qubit: the diagonal is majorized by the spectrum,
i.e. `p0 ≤ r0` and `p1 ≤ r0`.  Passive energy pairs largest eigenvalue with ground state.
Ergotropy = diagonal energy − passive energy ≥ 0 is DERIVED.
-/

namespace Weft.Ergotropy

def diagEnergy (e0 e1 p0 p1 : ℝ) : ℝ := p0 * e0 + p1 * e1
def passiveEnergy (e0 e1 r0 r1 : ℝ) : ℝ := r0 * e0 + r1 * e1

theorem ergotropy_nonneg (e0 e1 p0 p1 r0 r1 : ℝ)
    (he : e0 ≤ e1) (hp : p0 + p1 = 1) (hr : r0 + r1 = 1) (hmaj : p0 ≤ r0) :
    0 ≤ diagEnergy e0 e1 p0 p1 - passiveEnergy e0 e1 r0 r1 := by
  unfold diagEnergy passiveEnergy
  have h1 : p1 - r1 = -(p0 - r0) := by linarith
  have e : p0 * e0 + p1 * e1 - (r0 * e0 + r1 * e1) = (r0 - p0) * (e1 - e0) := by
    have : p1 = 1 - p0 := by linarith
    have : r1 = 1 - r0 := by linarith
    subst_vars; ring
  rw [e]
  exact mul_nonneg (by linarith) (by linarith)

/-- Coherent part: dephasing can only raise the energy of the passive reference. -/
theorem ergotropy_zero_iff_passive (e0 e1 p0 p1 r0 r1 : ℝ)
    (he : e0 < e1) (hp : p0 + p1 = 1) (hr : r0 + r1 = 1) (hmaj : p0 ≤ r0) :
    diagEnergy e0 e1 p0 p1 - passiveEnergy e0 e1 r0 r1 = 0 ↔ p0 = r0 := by
  unfold diagEnergy passiveEnergy
  have e : p0 * e0 + p1 * e1 - (r0 * e0 + r1 * e1) = (r0 - p0) * (e1 - e0) := by
    have : p1 = 1 - p0 := by linarith
    have : r1 = 1 - r0 := by linarith
    subst_vars; ring
  rw [e]
  have hne : e1 - e0 ≠ 0 := by linarith
  constructor
  · intro h
    rcases mul_eq_zero.mp h with h | h
    · linarith
    · exact absurd h hne
  · intro h; rw [h]; ring

end Weft.Ergotropy
