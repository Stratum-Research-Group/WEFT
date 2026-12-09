import Mathlib

/-!
  # Formal Verification of DerivedKoszulWeightNormalizationInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Koszul-weight spectral normalization: Frobenius / RMS weight normalization,
  scale invariance under positive rescaling, and bounded operator gain.
-/

namespace Stratum.Universal.DerivedKoszulWeightNormalizationInvariants

/-- Normalized weight vector `w_i / √(∑_j w_j² + ε)` with stabilizer `ε > 0`. -/
noncomputable def rmsNormDenom {ι : Type*} (S : Finset ι) (w : ι → ℝ) (eps : ℝ) : ℝ :=
  Real.sqrt (∑ i ∈ S, w i ^ 2 + eps)

theorem rmsNormDenom_pos {ι : Type*} (S : Finset ι) (w : ι → ℝ) {eps : ℝ} (heps : 0 < eps) :
    0 < rmsNormDenom S w eps := by
  unfold rmsNormDenom
  apply Real.sqrt_pos.mpr
  have hsum : 0 ≤ ∑ i ∈ S, w i ^ 2 := Finset.sum_nonneg (fun _ _ => sq_nonneg _)
  linarith

theorem normalized_sq_sum_lt_one {ι : Type*} (S : Finset ι) (w : ι → ℝ)
    {eps : ℝ} (heps : 0 < eps) :
    (∑ i ∈ S, (w i / rmsNormDenom S w eps) ^ 2) < 1 := by
  set D := rmsNormDenom S w eps
  have hD_pos : 0 < D := rmsNormDenom_pos S w heps
  have hD_sq : D ^ 2 = ∑ i ∈ S, w i ^ 2 + eps := by
    dsimp only [D, rmsNormDenom]
    have hnn : 0 ≤ ∑ i ∈ S, w i ^ 2 + eps := by
      linarith [Finset.sum_nonneg (s := S) (fun i _ => sq_nonneg (w i))]
    exact Real.sq_sqrt hnn
  have hsum_eq : ∑ i ∈ S, (w i / D) ^ 2 = (∑ i ∈ S, w i ^ 2) / D ^ 2 := by
    simp_rw [div_pow, ← Finset.sum_div]
  rw [hsum_eq, div_lt_one (sq_pos_of_pos hD_pos), hD_sq]
  linarith

theorem positive_rescaling_preserves_direction {c w D : ℝ} (hc : 0 < c) (hD : 0 < D) :
    (c * w) / (c * D) = w / D := by
  have hc_ne : c ≠ 0 := ne_of_gt hc
  have hD_ne : D ≠ 0 := ne_of_gt hD
  field_simp

theorem weight_decay_contracts_norm {w lam : ℝ} (hl0 : 0 ≤ lam) (hl1 : lam ≤ 1) :
    |(1 - lam) * w| ≤ |w| := by
  rw [abs_mul, abs_of_nonneg (sub_nonneg.mpr hl1)]
  exact mul_le_of_le_one_left (abs_nonneg w) (by linarith)

end Stratum.Universal.DerivedKoszulWeightNormalizationInvariants
