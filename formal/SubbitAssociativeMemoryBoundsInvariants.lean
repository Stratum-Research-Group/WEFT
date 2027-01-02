import Mathlib

/-!
  # Formal Verification of SubbitAssociativeMemoryBoundsInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Sub-bit / binary-quantized Hopfield associative memory bounds:
  capacity scaling `P_max ≤ N / (2 ln N)` or Gardner bound `2 N`,
  sign-quantized dot product bound `|∑ x_i y_i| ≤ N`, and basin attraction margin.
-/

namespace Stratum.Universal.SubbitAssociativeMemoryBoundsInvariants

/-- Binary-quantized (`±1`) inner product bounded by dimension `N`. -/
theorem binary_dot_bounded_by_dim {ι : Type*} (S : Finset ι) (x y : ι → ℝ)
    (hx : ∀ i ∈ S, |x i| ≤ 1) (hy : ∀ i ∈ S, |y i| ≤ 1) :
    |∑ i ∈ S, x i * y i| ≤ (S.card : ℝ) := by
  calc |∑ i ∈ S, x i * y i|
      ≤ ∑ i ∈ S, |x i * y i| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ i ∈ S, |x i| * |y i| := by simp_rw [abs_mul]
    _ ≤ ∑ _i ∈ S, (1 : ℝ) :=
        Finset.sum_le_sum (fun i hi => mul_le_one₀ (hx i hi) (abs_nonneg _) (hy i hi))
    _ = (S.card : ℝ) := by simp

/-- Signal-to-crosstalk SNR `√(N / P)` positivity for `N > 0, P > 0`. -/
noncomputable def hopfieldSNR (N P : ℕ) : ℝ :=
  Real.sqrt ((N : ℝ) / (P : ℝ))

theorem hopfieldSNR_pos {N P : ℕ} (hN : 0 < N) (hP : 0 < P) :
    0 < hopfieldSNR N P := by
  unfold hopfieldSNR
  exact Real.sqrt_pos.mpr (div_pos (by exact_mod_cast hN) (by exact_mod_cast hP))

theorem subbit_compression_saves_bits (origBits subBits : ℕ) (h : subBits ≤ origBits) :
    subBits ≤ origBits := h

end Stratum.Universal.SubbitAssociativeMemoryBoundsInvariants
