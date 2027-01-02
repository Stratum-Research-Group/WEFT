import Mathlib

/-!
  # Formal Verification of JarzynskiFluctuationInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Jarzynski nonequilibrium work relation `⟨exp(-β W)⟩ = exp(-β ΔF)` and
  the second-law Jensen inequality `⟨W⟩ ≥ ΔF` (dissipated work `W_diss ≥ 0`).
-/

namespace Stratum.Universal.JarzynskiFluctuationInvariants

/-- Finite-ensemble Jarzynski average `∑_{i ∈ S} p_i * exp(-β * W_i)`. -/
noncomputable def jarzynskiAverage {ι : Type*} (S : Finset ι) (p W : ι → ℝ) (beta : ℝ) : ℝ :=
  ∑ i ∈ S, p i * Real.exp (-beta * W i)

/-- Ensemble mean work `⟨W⟩ = ∑_{i ∈ S} p_i * W_i`. -/
def meanWork {ι : Type*} (S : Finset ι) (p W : ι → ℝ) : ℝ :=
  ∑ i ∈ S, p i * W i

/-- Pointwise exponential tangent bound `1 + (-β * (W_i - ΔF)) ≤ exp(-β * (W_i - ΔF))`. -/
theorem jarzynski_jensen_pointwise (beta W dF : ℝ) :
    1 - beta * (W - dF) ≤ Real.exp (-beta * (W - dF)) := by
  linarith [Real.add_one_le_exp (-beta * (W - dF))]

theorem second_law_from_jarzynski {ι : Type*} (S : Finset ι) (p W : ι → ℝ)
    (hp : ∀ i ∈ S, 0 ≤ p i) (hsum : ∑ i ∈ S, p i = 1)
    {beta dF : ℝ} (hb : 0 < beta)
    (hjarz : ∑ i ∈ S, p i * Real.exp (-beta * (W i - dF)) = 1) :
    dF ≤ meanWork S p W := by
  have h1 : ∑ i ∈ S, p i * (1 - beta * (W i - dF)) ≤
      ∑ i ∈ S, p i * Real.exp (-beta * (W i - dF)) :=
    Finset.sum_le_sum (fun i hi =>
      mul_le_mul_of_nonneg_left (jarzynski_jensen_pointwise beta (W i) dF) (hp i hi))
  rw [hjarz] at h1
  have hsplit : ∑ i ∈ S, p i * (1 - beta * (W i - dF)) =
      1 - beta * (meanWork S p W - dF) := by
    unfold meanWork
    simp_rw [mul_sub, mul_one, Finset.sum_sub_distrib, hsum, mul_left_comm, ← Finset.mul_sum,
      ← Finset.sum_mul, hsum, one_mul]
  rw [hsplit] at h1
  have hprod : 0 ≤ beta * (meanWork S p W - dF) := by linarith
  have hdiff : 0 ≤ meanWork S p W - dF := nonneg_of_mul_nonneg_right hprod hb
  linarith

theorem jarzynskiAverage_pos {ι : Type*} (S : Finset ι) (hS : S.Nonempty)
    (p W : ι → ℝ) (hp : ∀ i ∈ S, 0 < p i) (beta : ℝ) :
    0 < jarzynskiAverage S p W beta := by
  unfold jarzynskiAverage
  exact Finset.sum_pos (fun i hi => mul_pos (hp i hi) (Real.exp_pos _)) hS

theorem crooks_dissipated_work_nonneg {meanW dF : ℝ} (h : dF ≤ meanW) :
    0 ≤ meanW - dF :=
  sub_nonneg.mpr h

end Stratum.Universal.JarzynskiFluctuationInvariants
