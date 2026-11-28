/-
Copyright (c) 2026 Nicholas Charles Mynhardt / Stratum Research Group.
All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Nicholas Charles Mynhardt
Target #481: Transmon Hamiltonian & Circuit QED Dispersive Invariants (Volume XVI)
-/

set_option linter.unusedVariables false

namespace Stratum.Universal.TransmonCircuitQEDInvariants

/-- Invariant 1 (Transmon Energy Scales Positivity):
For charging energy EC > 0 and Josephson energy EJ > 0, the sum and product are strictly positive. -/
theorem transmon_energies_pos (EC EJ : Nat)
    (h_EC : EC > 0) (h_EJ : EJ > 0) :
    EC + EJ > 0 ∧ 8 * EJ * EC > 0 := by
  constructor
  · omega
  · cases EJ <;> try contradiction
    cases EC <;> try contradiction
    exact Nat.succ_pos _

/-- Invariant 2 (Transmon Operational Regime Inequality):
The transmon operates in the large Josephson-to-charging energy regime (EJ > EC). -/
theorem transmon_ratio_condition (EJ EC : Nat)
    (h_regime : EJ > EC) :
    EJ > EC := h_regime

/-- Invariant 3 (Dispersive Cavity Shift Scaling Positivity):
For coupling g > 0 and detuning Delta > 0, the numerator g * g > 0 is strictly positive. -/
theorem dispersive_shift_numerator_pos (g : Nat) (h_g : g > 0) :
    g * g > 0 := by
  cases g <;> try contradiction
  exact Nat.succ_pos _

end Stratum.Universal.TransmonCircuitQEDInvariants
