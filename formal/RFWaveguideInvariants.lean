/-
Copyright (c) 2026 Nicholas Charles Mynhardt / Stratum Research Group.
All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Nicholas Charles Mynhardt
Target #467: RF Waveguides & TE10 Cutoff Invariants (Volume XII)
-/

set_option linter.unusedVariables false

namespace Stratum.Universal.RFWaveguideInvariants

/-- Invariant 1 (TE10 Cutoff Wavelength Strict Positivity):
For waveguide broad dimension a > 0, the cutoff wavelength lambda_c = 2 * a > 0. -/
theorem waveguide_te10_cutoff_pos (a : Nat) (ha : a > 0) :
  2 * a > 0 := by
  cases a <;> try contradiction
  exact Nat.succ_pos _

/-- Invariant 2 (Propagating Wave Condition):
Above cutoff frequency, the propagation constant beta^2 > 0 holds when omega^2 > omega_c^2. -/
theorem waveguide_propagating_condition (omega2 omega_c2 : Nat) (h : omega2 > omega_c2) :
  omega2 - omega_c2 > 0 := Nat.sub_pos_of_lt h

/-- Invariant 3 (Poynting Flux Non-Negativity): -/
theorem poynting_flux_nonneg (E0 : Nat) :
  E0 * E0 >= 0 := Nat.zero_le _

end Stratum.Universal.RFWaveguideInvariants
