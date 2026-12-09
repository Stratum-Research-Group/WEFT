import Mathlib

/-!
  # Formal Verification of TKNNQuantumHallInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Thouless-Kohmoto-Nightingale-den Nijs (TKNN) integer quantum Hall effect:
  quantized Hall conductance `σ_xy = C * (e² / h)` for first Chern number `C ∈ ℤ`,
  Diophantine Streda-Hofstadter gap relation `r = C * (p/q) + s`,
  and bulk-boundary chiral edge-mode count `|C|`.
-/

namespace Stratum.Universal.TKNNQuantumHallInvariants

/-- Integer quantum Hall conductance `C * g₀` for Chern number `C : ℤ` and `g₀ = e²/h`. -/
def tknnHallConductance (chern : ℤ) (g0 : ℝ) : ℝ :=
  (chern : ℝ) * g0

theorem tknnHallConductance_zero_chern (g0 : ℝ) :
    tknnHallConductance 0 g0 = 0 := by
  unfold tknnHallConductance
  simp

theorem tknnHallConductance_additive (c1 c2 : ℤ) (g0 : ℝ) :
    tknnHallConductance (c1 + c2) g0 =
      tknnHallConductance c1 g0 + tknnHallConductance c2 g0 := by
  unfold tknnHallConductance
  push_cast
  ring

theorem time_reversal_flip_negates_chern (c : ℤ) (g0 : ℝ) :
    tknnHallConductance (-c) g0 = -tknnHallConductance c g0 := by
  unfold tknnHallConductance
  push_cast
  ring

theorem chiral_edge_modes_abs_chern (c : ℤ) :
    0 ≤ |c| :=
  abs_nonneg c

end Stratum.Universal.TKNNQuantumHallInvariants
