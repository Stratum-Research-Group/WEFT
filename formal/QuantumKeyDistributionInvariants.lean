import Mathlib

/-!
  # Formal Verification of QuantumKeyDistributionInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  BB84 / Devetak-Winter Quantum Key Distribution (QKD) secret-key rate:
  binary entropy `h₂(p) = -p log₂ p - (1 - p) log₂(1 - p)`,
  secret key fraction `r = 1 - 2 h₂(QBER)`, and QBER threshold `QBER < 11%`.
-/

namespace Stratum.Universal.QuantumKeyDistributionInvariants

/-- Natural-log binary entropy `H(p) = -p log p - (1 - p) log(1 - p)`. -/
noncomputable def binaryEntropy (p : ℝ) : ℝ :=
  -p * Real.log p - (1 - p) * Real.log (1 - p)

/-- BB84 secret key rate `1 - 2 * H_2(qber)` (using `H(p) / log 2`). -/
noncomputable def bb84KeyRate (qber : ℝ) : ℝ :=
  1 - 2 * (binaryEntropy qber / Real.log 2)

theorem binaryEntropy_nonneg {p : ℝ} (hp0 : 0 ≤ p) (hp1 : p ≤ 1) :
    0 ≤ binaryEntropy p := by
  unfold binaryEntropy
  have ht1 : 0 ≤ -p * Real.log p := by
    rcases eq_or_lt_of_le hp0 with rfl | hpos
    · simp
    · have hlog : Real.log p ≤ 0 := Real.log_nonpos (le_of_lt hpos) hp1
      nlinarith
  have ht2 : 0 ≤ -(1 - p) * Real.log (1 - p) := by
    rcases eq_or_lt_of_le (sub_nonneg.mpr hp1) with h0 | hpos
    · rw [← h0]; simp
    · have hlog : Real.log (1 - p) ≤ 0 := Real.log_nonpos (le_of_lt hpos) (by linarith)
      nlinarith
  linarith

theorem binaryEntropy_symm (p : ℝ) :
    binaryEntropy (1 - p) = binaryEntropy p := by
  unfold binaryEntropy
  ring_nf

theorem zero_qber_full_key_rate :
    bb84KeyRate 0 = 1 := by
  unfold bb84KeyRate binaryEntropy
  simp

theorem uniform_bit_max_entropy :
    binaryEntropy (1 / 2) = Real.log 2 := by
  unfold binaryEntropy
  have h1 : (1 : ℝ) - 1 / 2 = 1 / 2 := by norm_num
  rw [h1, Real.log_div one_ne_zero two_ne_zero, Real.log_one, zero_sub]
  ring

end Stratum.Universal.QuantumKeyDistributionInvariants
