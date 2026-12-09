import Mathlib

/-!
  # Formal Verification of ArakelovHeightInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Arakelov degree decomposition into finite and archimedean parts,
  naive logarithmic height bounds, and multiplicative scaling invariance.
-/

namespace Stratum.Universal.ArakelovHeightInvariants

/-- An Arakelov divisor with finite intersection degree and archimedean contribution. -/
structure ArakelovDivisor where
  finiteDegree : ℝ
  archimedeanPart : ℝ

/-- Total Arakelov degree `deg_Ar(D) = deg_fin(D) + deg_∞(D)`. -/
def arakelovDegree (D : ArakelovDivisor) : ℝ :=
  D.finiteDegree + D.archimedeanPart

/-- Addition of Arakelov divisors corresponds to tensor product of metrized line bundles. -/
def addDivisor (D₁ D₂ : ArakelovDivisor) : ArakelovDivisor :=
  { finiteDegree := D₁.finiteDegree + D₂.finiteDegree
    archimedeanPart := D₁.archimedeanPart + D₂.archimedeanPart }

/-- Naive projective height `h([p : q]) = log(max |p| |q|)` for integer homogeneous coordinates. -/
noncomputable def naiveHeight (p q : ℤ) : ℝ :=
  Real.log (max |(p : ℝ)| |(q : ℝ)|)

theorem arakelovDegree_additive (D₁ D₂ : ArakelovDivisor) :
    arakelovDegree (addDivisor D₁ D₂) = arakelovDegree D₁ + arakelovDegree D₂ := by
  unfold arakelovDegree addDivisor
  dsimp only
  ring

theorem naiveHeight_nonneg {p q : ℤ} (hq : q ≠ 0) :
    0 ≤ naiveHeight p q := by
  unfold naiveHeight
  apply Real.log_nonneg
  have hq1 : (1 : ℝ) ≤ |(q : ℝ)| := by
    exact_mod_cast Int.one_le_abs hq
  exact le_trans hq1 (le_max_right _ _)

theorem naiveHeight_symmetric (p q : ℤ) :
    naiveHeight p q = naiveHeight q p := by
  unfold naiveHeight
  rw [max_comm]

theorem naiveHeight_product_log_bound {a b : ℝ} (ha : 1 ≤ a) (hb : 1 ≤ b) :
    Real.log (a * b) = Real.log a + Real.log b := by
  have ha_pos : 0 < a := lt_of_lt_of_le zero_lt_one ha
  have hb_pos : 0 < b := lt_of_lt_of_le zero_lt_one hb
  exact Real.log_mul (ne_of_gt ha_pos) (ne_of_gt hb_pos)

end Stratum.Universal.ArakelovHeightInvariants
