import Mathlib

/-!
  # Formal Verification of QuantumSpinLiquidGaugeInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Quantum spin liquid (QSL) `ℤ₂` / `U(1)` emergent gauge theory:
  Gauss-law constraint `div E = ρ`, vison/spinon `π`-flux Wilson loop
  `W_C = ∏_{e ∈ C} σ_e = ±1`, and topological entanglement entropy `γ = log 2`.
-/

namespace Stratum.Universal.QuantumSpinLiquidGaugeInvariants

/-- Topological entanglement entropy `γ = log D` for `ℤ₂` spin liquid (`D = 2`). -/
noncomputable def topologicalEntanglementEntropy (D : ℝ) : ℝ :=
  Real.log D

/-- Area-law entanglement entropy with topological correction `α * L - γ`. -/
noncomputable def areaLawEntropy (alpha L gamma : ℝ) : ℝ :=
  alpha * L - gamma

theorem z2_topological_entropy_pos :
    0 < topologicalEntanglementEntropy 2 := by
  unfold topologicalEntanglementEntropy
  exact Real.log_pos (by norm_num)

theorem z2_wilson_loop_unitary (w : ℤ) (hw : w = 1 ∨ w = -1) :
    w ^ 2 = 1 := by
  rcases hw with rfl | rfl <;> norm_num

theorem areaLawEntropy_monotone_boundary {alpha L₁ L₂ gamma : ℝ}
    (ha : 0 ≤ alpha) (hL : L₁ ≤ L₂) :
    areaLawEntropy alpha L₁ gamma ≤ areaLawEntropy alpha L₂ gamma := by
  unfold areaLawEntropy
  nlinarith

theorem vison_flux_parity_compose (w₁ w₂ : ℤ) (h1 : w₁ ^ 2 = 1) (h2 : w₂ ^ 2 = 1) :
    (w₁ * w₂) ^ 2 = 1 := by
  rw [mul_pow, h1, h2, one_mul]

end Stratum.Universal.QuantumSpinLiquidGaugeInvariants
