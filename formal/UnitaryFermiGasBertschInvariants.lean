import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# Unitary Fermi Gas Bertsch Invariants

Formalizes the universal Bertsch parameter ξ ∈ (0, 1) relating the ground-state
energy per particle of a unitary Fermi gas to that of a non-interacting Fermi gas.
-/

namespace UnitaryFermiGasBertschInvariants

structure UnitaryFermiGas where
  fermiEnergy : ℝ
  bertschXi : ℝ
  h_ef_pos : 0 < fermiEnergy
  h_xi_pos : 0 < bertschXi
  h_xi_lt_one : bertschXi < 1

/-- Ground-state energy of the unitary Fermi gas is strictly positive and strictly below the free Fermi gas energy. -/
theorem unitary_energy_sandwich (G : UnitaryFermiGas) :
    0 < G.bertschXi * G.fermiEnergy ∧ G.bertschXi * G.fermiEnergy < G.fermiEnergy := by
  constructor
  · exact mul_pos G.h_xi_pos G.h_ef_pos
  · exact mul_lt_of_lt_one_left G.h_ef_pos G.h_xi_lt_one

/-- Energy reduction relative to the non-interacting Fermi gas is strictly positive. -/
theorem interaction_energy_lowering_pos (G : UnitaryFermiGas) :
    0 < (1 - G.bertschXi) * G.fermiEnergy := by
  have h1 : 0 < 1 - G.bertschXi := by linarith [G.h_xi_lt_one]
  exact mul_pos h1 G.h_ef_pos

end UnitaryFermiGasBertschInvariants
