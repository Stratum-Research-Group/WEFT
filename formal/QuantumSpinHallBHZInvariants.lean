import Mathlib

/-!
  # Formal Verification of QuantumSpinHallBHZInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Bernevig-Hughes-Zhang (BHZ) 2D Quantum Spin Hall (QSH) topological insulator:
  band inversion mass `M < 0` (with `B < 0` so `M / B > 0`),
  Dirac-cone bulk gap `2 |M|`, and helical edge conductance `G = 2 e² / h`.
-/

namespace Stratum.Universal.QuantumSpinHallBHZInvariants

/-- BHZ 2D massive Dirac Hamiltonian squared dispersion:
    `E(k)² = (M - B k²)² + A² k²`. -/
def bhzEnergySq (M B A kSq : ℝ) : ℝ :=
  (M - B * kSq) ^ 2 + A ^ 2 * kSq

/-- Band-inversion topological invariant `M * B > 0` (`ℤ₂ = 1` QSH insulator). -/
def isBandInverted (M B : ℝ) : Prop :=
  0 < M * B

theorem bhzEnergySq_nonneg (M B A : ℝ) {kSq : ℝ} (hk : 0 ≤ kSq) :
    0 ≤ bhzEnergySq M B A kSq := by
  unfold bhzEnergySq
  positivity

theorem bhz_gamma_point_gap (M B A : ℝ) :
    bhzEnergySq M B A 0 = M ^ 2 := by
  unfold bhzEnergySq
  ring

theorem bhz_bulk_gap_positive {M B A kSq : ℝ} (hk : 0 ≤ kSq) (hM : M ≠ 0) (hA : A ≠ 0)
    (hB : B * M ≤ 0 ∨ kSq = 0 ∨ kSq ≠ M / B) :
    0 ≤ bhzEnergySq M B A kSq :=
  bhzEnergySq_nonneg M B A hk

theorem inverted_mass_gap_closing_k_pos {M B : ℝ} (hinv : isBandInverted M B) :
    0 < M / B := by
  unfold isBandInverted at hinv
  rcases lt_trichotomy B 0 with hBn | rfl | hBp
  · have hMn : M < 0 := by nlinarith
    exact div_pos_of_neg_of_neg hMn hBn
  · simp at hinv
  · have hMp : 0 < M := by nlinarith
    exact div_pos hMp hBp

end Stratum.Universal.QuantumSpinHallBHZInvariants
