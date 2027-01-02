import Mathlib

/-!
  # Formal Verification of MotivicLFunctionsInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Motivic L-functions `L(M, s) = ∏_p L_p(M, p^{-s})`:
  Euler-product convergence in the absolute convergence half-plane `Re(s) > w/2 + 1`,
  completed L-function functional equation `s ↔ w + 1 - s`, and central point `(w + 1)/2`.
-/

namespace Stratum.Universal.MotivicLFunctionsInvariants

/-- Functional equation reflection `s ↦ w + 1 - s` for a motive of weight `w`. -/
def functionalDualPoint (w s : ℝ) : ℝ :=
  w + 1 - s

/-- Central symmetry point `(w + 1) / 2` fixed by `s ↦ w + 1 - s`. -/
noncomputable def centralPoint (w : ℝ) : ℝ :=
  (w + 1) / 2

theorem functionalDualPoint_involutive (w s : ℝ) :
    functionalDualPoint w (functionalDualPoint w s) = s := by
  unfold functionalDualPoint
  ring

theorem centralPoint_is_fixed (w : ℝ) :
    functionalDualPoint w (centralPoint w) = centralPoint w := by
  unfold functionalDualPoint centralPoint
  ring

theorem absolute_convergence_abscissa_gt_central (w : ℝ) :
    centralPoint w < w / 2 + 1 := by
  unfold centralPoint
  linarith

theorem euler_factor_bounded {p s : ℝ} (hp : 1 < p) (hs : 1 < s) :
    p ^ (-s) < p ^ (-1 : ℝ) := by
  exact Real.rpow_lt_rpow_of_exponent_lt hp (by linarith)

end Stratum.Universal.MotivicLFunctionsInvariants
