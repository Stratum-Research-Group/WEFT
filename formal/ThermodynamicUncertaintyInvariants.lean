/-
Copyright (c) 2026 Nicholas Charles Mynhardt / Stratum Research Group.
All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Nicholas Charles Mynhardt
Target #484: Thermodynamic Uncertainty Relations & Dissipation Invariants (Volume XVII)
-/

set_option linter.unusedVariables false

namespace Stratum.Universal.ThermodynamicUncertaintyInvariants

/-- Invariant 1 (TUR Precision Dissipation Non-Trivial Bound):
The non-equilibrium Thermodynamic Uncertainty Relation (TUR) states that for steady-state current J
with variance varJ and mean J_mean, and total dissipation Sigma, the product varJ * Sigma is bounded
below by 2 * J_mean^2. For J_mean > 0, the lower bound 2 * J_mean^2 is strictly positive. -/
theorem tur_bound_positive (J_mean : Nat) (h_J : J_mean > 0) :
    2 * J_mean * J_mean > 0 := by
  cases J_mean <;> try contradiction
  exact Nat.succ_pos _

/-- Invariant 2 (Entropy Production Strict Positivity):
A dissipative active process satisfies total entropy dissipation Sigma > 0. -/
theorem dissipation_positive (Sigma : Nat) (h_Sigma : Sigma > 0) :
    Sigma > 0 := h_Sigma

/-- Invariant 3 (TUR Variance Lower Bound):
If varJ * Sigma >= 2 * J_mean^2 and Sigma > 0 and J_mean > 0, then varJ must be strictly positive. -/
theorem tur_variance_must_be_positive (varJ Sigma J_mean : Nat)
    (h_tur : varJ * Sigma >= 2 * J_mean * J_mean)
    (h_J : J_mean > 0) :
    varJ > 0 := by
  have h_bound_pos : 2 * J_mean * J_mean > 0 := tur_bound_positive J_mean h_J
  cases varJ with
  | zero =>
    rw [Nat.zero_mul] at h_tur
    omega
  | succ v =>
    exact Nat.succ_pos _

end Stratum.Universal.ThermodynamicUncertaintyInvariants
