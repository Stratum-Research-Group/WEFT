-- WEFT:PROTECTED (hand-written; auto_upgrade must not overwrite)
import Mathlib

/-! MBL entanglement S(t)=min(Ssat, S0+ξ ln(1+Jt)): ≥S0, ≤Ssat, monotone in t. -/
namespace Weft.MBL

noncomputable def entropy (S0 Ssat ξ J t : ℝ) : ℝ := min Ssat (S0 + ξ * Real.log (1 + J * t))

theorem entropy_ge_init (S0 Ssat ξ J t : ℝ) (hs : S0 ≤ Ssat) (hξ : 0 ≤ ξ) (hJ : 0 ≤ J) (ht : 0 ≤ t) :
    S0 ≤ entropy S0 Ssat ξ J t := by
  unfold entropy
  have : 0 ≤ Real.log (1 + J * t) := Real.log_nonneg (by nlinarith [mul_nonneg hJ ht])
  exact le_min hs (by nlinarith)

theorem entropy_le_sat (S0 Ssat ξ J t : ℝ) : entropy S0 Ssat ξ J t ≤ Ssat := min_le_left _ _

theorem entropy_mono (S0 Ssat ξ J : ℝ) (hξ : 0 ≤ ξ) (hJ : 0 ≤ J) {t u : ℝ}
    (ht : 0 ≤ t) (h : t ≤ u) : entropy S0 Ssat ξ J t ≤ entropy S0 Ssat ξ J u := by
  unfold entropy
  apply min_le_min_left
  have : Real.log (1 + J * t) ≤ Real.log (1 + J * u) :=
    Real.log_le_log (by nlinarith [mul_nonneg hJ ht]) (by nlinarith)
  nlinarith

/-- Zero DC conductivity is a modelling statement: conserved l-bits ⇒ no transport. -/
theorem entropy_at_zero (S0 Ssat ξ J : ℝ) (hs : S0 ≤ Ssat) :
    entropy S0 Ssat ξ J 0 = S0 := by
  unfold entropy; simp [hs]

end Weft.MBL
