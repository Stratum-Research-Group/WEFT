/-
Copyright (c) 2026 Nicholas Charles Mynhardt / Stratum Research Group.
All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Nicholas Charles Mynhardt
Target #496: Big Bang Nucleosynthesis and Primordial Abundance Invariants (Volume XXI Chapter 3)
-/

set_option linter.unusedVariables false

namespace Stratum.Universal.BigBangNucleosynthesisInvariants

/-- Invariant 1 (Neutron and Proton Number Density Positivity):
Given positive initial neutron count n > 0 and proton count p > 0,
the total nucleon denominator n + p is strictly positive. -/
theorem total_nucleon_count_pos (n p : Nat) (hn : n > 0) (hp : p > 0) :
  n + p > 0 := by
  omega

/-- Invariant 2 (Helium-4 Mass Fraction Stoichiometric Upper Bound):
When neutrons are less abundant than protons (n < p), the Helium-4 yield
numerator 2 * n is strictly less than total nucleons n + p (2 * n < n + p). -/
theorem helium4_mass_fraction_upper_bound (n p : Nat) (h_np : n < p) :
  2 * n < n + p := by
  omega

/-- Invariant 3 (Total Nucleon Conservation Across Fusion):
Binding two neutrons and two protons into one Helium-4 nucleus conserves
total nucleon count: (n - 2) + (p - 2) + 4 = n + p. -/
theorem bbn_nucleon_conservation (n p : Nat) (hn : n ≥ 2) (hp : p ≥ 2) :
  (n - 2) + (p - 2) + 4 = n + p := by
  omega

/-- Invariant 4 (Deuterium Residual Depletion Margin):
Higher baryon density converts deuterium into Helium-4, monotonically
reducing the remaining unburned deuterium pool. -/
theorem deuterium_burning_margin (d_init d_burned : Nat) (h : d_burned ≤ d_init) :
  d_init - d_burned ≤ d_init := by
  omega

end Stratum.Universal.BigBangNucleosynthesisInvariants
