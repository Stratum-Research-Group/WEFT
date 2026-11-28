/-
Copyright (c) 2026 Nicholas Charles Mynhardt / Stratum Research Group.
All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Nicholas Charles Mynhardt
Target #478: Mantle Convection, Rayleigh Numbers & Plume Invariants (Volume XV)
-/

set_option linter.unusedVariables false

namespace Stratum.Universal.MantleConvectionInvariants

/-- Invariant 1 (Rayleigh Driving Buoyancy Numerator Strict Positivity):
Thermal buoyancy driving product rho0 * g * alpha * deltaT * d3 > 0 for positive physical parameters. -/
theorem rayleigh_numerator_pos (rho0 g alpha deltaT d3 : Nat)
    (h_rho : rho0 > 0) (h_g : g > 0) (h_alpha : alpha > 0) (h_deltaT : deltaT > 0) (h_d3 : d3 > 0) :
    rho0 * g * alpha * deltaT * d3 > 0 := by
  cases rho0 <;> try contradiction
  cases g <;> try contradiction
  cases alpha <;> try contradiction
  cases deltaT <;> try contradiction
  cases d3 <;> try contradiction
  exact Nat.succ_pos _

/-- Invariant 2 (Nusselt Number Convective Dominance):
In a convective system, the Nusselt transport number Nu = 1 + c * (Ra - Ra_c) strictly exceeds 1
whenever Rayleigh number Ra > Ra_c and coupling c > 0. -/
theorem nusselt_convective_dominance (c Ra Ra_c : Nat)
    (h_c : c > 0) (h_supercrit : Ra > Ra_c) :
    1 + c * (Ra - Ra_c) > 1 := by
  have h_diff : Ra - Ra_c >= 1 := Nat.sub_pos_of_lt h_supercrit
  have h_c_ge : c >= 1 := h_c
  have h_prod : c * (Ra - Ra_c) >= 1 := Nat.le_trans (by decide) (Nat.mul_le_mul h_c_ge h_diff)
  omega

end Stratum.Universal.MantleConvectionInvariants
