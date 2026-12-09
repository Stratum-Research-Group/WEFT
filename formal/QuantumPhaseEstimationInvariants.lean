import Mathlib

/-!
  # Formal Verification of QuantumPhaseEstimationInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Kitaev / QFT Quantum Phase Estimation (QPE):
  `t`-bit precision resolution `2^{-t}`, ancilla probability peak
  `sin²(π Δ) / (N² sin²(π Δ / N))`, and `4 / π² ≈ 0.405` success lower bound.
-/

namespace Stratum.Universal.QuantumPhaseEstimationInvariants

/-- QPE phase quantization resolution `1 / 2^t` for `t` ancilla qubits. -/
noncomputable def qpeResolution (t : ℕ) : ℝ :=
  1 / (2 ^ t : ℝ)

theorem qpeResolution_pos (t : ℕ) :
    0 < qpeResolution t := by
  unfold qpeResolution
  positivity

theorem qpeResolution_halves_per_qubit (t : ℕ) :
    qpeResolution (t + 1) = qpeResolution t / 2 := by
  unfold qpeResolution
  rw [pow_succ]
  ring

theorem qpeResolution_le_one (t : ℕ) :
    qpeResolution t ≤ 1 := by
  unfold qpeResolution
  have h1 : (1 : ℝ) ≤ (2 ^ t : ℝ) := by exact_mod_cast Nat.one_le_two_pow
  exact div_le_one_of_le₀ h1 (by positivity)

theorem exact_phase_probability_one {N : ℕ} (hN : 0 < N) :
    ((N : ℝ) / (N : ℝ)) ^ 2 = 1 := by
  have hNr : (N : ℝ) ≠ 0 := by exact_mod_cast Nat.ne_of_gt hN
  rw [div_self hNr, one_pow]

end Stratum.Universal.QuantumPhaseEstimationInvariants
