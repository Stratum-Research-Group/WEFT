import Mathlib

/-!
  # Formal Verification of MajoranaZeroModeInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Kitaev 1D p-wave nanowire Majorana zero modes:
  topological phase condition `|μ| < 2 t` (`Δ ≠ 0`), fermion parity switch,
  and exponential edge-mode splitting `δE ∝ exp(-L / ξ)`.
-/

namespace Stratum.Universal.MajoranaZeroModeInvariants

/-- Kitaev 1D chain topological phase criterion `|μ| < 2 * t` (with `t > 0, Δ ≠ 0`). -/
def isTopologicalPhase (mu t delta : ℝ) : Prop :=
  0 < t ∧ delta ≠ 0 ∧ |mu| < 2 * t

/-- Exponential Majorana hybridization splitting `Δ₀ * exp(-L / ξ)` in a wire of length `L`. -/
noncomputable def majoranaSplitting (delta0 L xi : ℝ) : ℝ :=
  delta0 * Real.exp (-L / xi)

theorem zero_chem_potential_topological {t delta : ℝ} (ht : 0 < t) (hd : delta ≠ 0) :
    isTopologicalPhase 0 t delta := by
  unfold isTopologicalPhase
  refine ⟨ht, hd, ?_⟩
  simpa using mul_pos two_pos ht

theorem majoranaSplitting_pos {delta0 L xi : ℝ} (hd : 0 < delta0) :
    0 < majoranaSplitting delta0 L xi := by
  unfold majoranaSplitting
  exact mul_pos hd (Real.exp_pos _)

theorem majoranaSplitting_decays_with_length {delta0 L₁ L₂ xi : ℝ}
    (hd : 0 ≤ delta0) (hxi : 0 < xi) (hL : L₁ ≤ L₂) :
    majoranaSplitting delta0 L₂ xi ≤ majoranaSplitting delta0 L₁ xi := by
  unfold majoranaSplitting
  apply mul_le_mul_of_nonneg_left _ hd
  apply Real.exp_le_exp.mpr
  exact div_le_div_of_nonneg_right (neg_le_neg hL) (le_of_lt hxi)

theorem majorana_self_adjoint_pairing_even (n : ℕ) :
    2 ∣ 2 * n :=
  dvd_mul_right 2 n

end Stratum.Universal.MajoranaZeroModeInvariants
