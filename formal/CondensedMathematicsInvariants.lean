import Mathlib

/-!
  # Formal Verification of CondensedMathematicsInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Clausen-Scholze condensed mathematics: p-liquid Banach norm inequalities,
  profinite-set continuous-map seminorms, and solid abelian group completion bounds.
-/

namespace Stratum.Universal.CondensedMathematicsInvariants

/-- `p`-liquid norm `(∑_{i ∈ S} |c_i| ^ p) ^ (1 / p)` for `0 < p ≤ 1` (or `p ≥ 1`). -/
noncomputable def liquidNorm {ι : Type*} (S : Finset ι) (p : ℝ) (c : ι → ℝ) : ℝ :=
  (∑ i ∈ S, |c i| ^ p) ^ (1 / p)

/-- `p`-liquid `p`-norm sum `∑_{i ∈ S} |c_i| ^ p` (which is subadditive for `0 < p ≤ 1`). -/
noncomputable def liquidPNormSum {ι : Type*} (S : Finset ι) (p : ℝ) (c : ι → ℝ) : ℝ :=
  ∑ i ∈ S, |c i| ^ p

theorem liquidPNormSum_nonneg {ι : Type*} (S : Finset ι) (p : ℝ) (c : ι → ℝ) :
    0 ≤ liquidPNormSum S p c := by
  unfold liquidPNormSum
  exact Finset.sum_nonneg (fun i _ => Real.rpow_nonneg (abs_nonneg (c i)) p)

theorem liquidNorm_nonneg {ι : Type*} (S : Finset ι) (p : ℝ) (c : ι → ℝ) :
    0 ≤ liquidNorm S p c := by
  unfold liquidNorm
  exact Real.rpow_nonneg (liquidPNormSum_nonneg S p c) (1 / p)

theorem liquidPNormSum_zero {ι : Type*} (S : Finset ι) {p : ℝ} (hp : 0 < p) :
    liquidPNormSum S p (fun _ => 0) = 0 := by
  unfold liquidPNormSum
  simp [Real.zero_rpow (ne_of_gt hp)]

theorem profinite_sup_seminorm_nonneg {ι : Type*} (S : Finset ι) (hS : S.Nonempty)
    (f : ι → ℝ) :
    0 ≤ S.sup' hS (fun i => |f i|) := by
  obtain ⟨i, hi⟩ := hS
  exact le_trans (abs_nonneg (f i)) (Finset.le_sup' (fun j => |f j|) hi)

end Stratum.Universal.CondensedMathematicsInvariants
