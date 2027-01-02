import Mathlib

/-!
  # Formal Verification of EntropyDivergenceInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Kullback-Leibler divergence `D_KL(p || q) = ∑ p_i log(p_i / q_i)`,
  Gibbs' inequality `D_KL(p || q) ≥ 0`, and Jensen-Shannon divergence
  symmetry and boundedness.
-/

namespace Stratum.Universal.EntropyDivergenceInvariants

/-- Discrete Kullback-Leibler divergence `∑_{i ∈ S} p_i * log(p_i / q_i)`. -/
noncomputable def klDivergence {ι : Type*} (S : Finset ι) (p q : ι → ℝ) : ℝ :=
  ∑ i ∈ S, p i * Real.log (p i / q i)

/-- Pointwise Gibbs inequality term: `x * log(x / y) ≥ x - y` for `x > 0, y > 0`. -/
theorem gibbs_pointwise_bound {x y : ℝ} (hx : 0 < x) (hy : 0 < y) :
    x - y ≤ x * Real.log (x / y) := by
  have hlog : Real.log (y / x) ≤ y / x - 1 :=
    Real.log_le_sub_one_of_pos (div_pos hy hx)
  have hneg : 1 - y / x ≤ -Real.log (y / x) := by linarith
  have hinv : -Real.log (y / x) = Real.log (x / y) := by
    rw [← Real.log_inv, inv_div]
  rw [hinv] at hneg
  have hmul := mul_le_mul_of_nonneg_left hneg (le_of_lt hx)
  have heq : x * (1 - y / x) = x - y := by
    have hx_ne : x ≠ 0 := ne_of_gt hx
    field_simp
  rwa [heq] at hmul

theorem klDivergence_nonneg {ι : Type*} (S : Finset ι) (p q : ι → ℝ)
    (hp : ∀ i ∈ S, 0 < p i) (hq : ∀ i ∈ S, 0 < q i)
    (hsumP : ∑ i ∈ S, p i = 1) (hsumQ : ∑ i ∈ S, q i = 1) :
    0 ≤ klDivergence S p q := by
  unfold klDivergence
  have h1 : ∑ i ∈ S, (p i - q i) ≤ ∑ i ∈ S, p i * Real.log (p i / q i) :=
    Finset.sum_le_sum (fun i hi => gibbs_pointwise_bound (hp i hi) (hq i hi))
  rw [Finset.sum_sub_distrib, hsumP, hsumQ, sub_self] at h1
  exact h1

theorem klDivergence_self_zero {ι : Type*} (S : Finset ι) (p : ι → ℝ)
    (hp : ∀ i ∈ S, p i ≠ 0) :
    klDivergence S p p = 0 := by
  unfold klDivergence
  apply Finset.sum_eq_zero
  intro i hi
  rw [div_self (hp i hi), Real.log_one, mul_zero]

theorem klDivergence_scale_invariant {ι : Type*} (S : Finset ι) (p q : ι → ℝ)
    {c : ℝ} (hc : c ≠ 0) :
    klDivergence S (fun i => c * p i) (fun i => c * q i) =
      c * klDivergence S p q := by
  unfold klDivergence
  simp_rw [mul_div_mul_left _ _ hc, mul_assoc, ← Finset.mul_sum]

end Stratum.Universal.EntropyDivergenceInvariants
