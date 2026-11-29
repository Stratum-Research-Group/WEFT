-- WEFT:PROTECTED (hand-written; auto_upgrade must not overwrite)
import Mathlib

/-! Homodyne noise S(x)=1-η·C/(1+C)·1/(1+x²): 0<S≤1, monotone in x≥0. -/
namespace Weft.Squeezing

noncomputable def noise (η C x : ℝ) : ℝ := 1 - η * C / (1 + C) * (1 / (1 + x ^ 2))

theorem noise_le_one (η C x : ℝ) (hη : 0 ≤ η) (hC : 0 ≤ C) : noise η C x ≤ 1 := by
  unfold noise
  have : 0 ≤ η * C / (1 + C) * (1 / (1 + x ^ 2)) := by positivity
  linarith

theorem noise_pos (η C x : ℝ) (hη0 : 0 ≤ η) (hη : η ≤ 1) (hC : 0 ≤ C) : 0 < noise η C x := by
  unfold noise
  have h1 : η * C / (1 + C) < 1 := by
    rw [div_lt_one (by linarith)]; nlinarith
  have h2 : 1 / (1 + x ^ 2) ≤ 1 := by
    rw [div_le_one (by positivity)]; nlinarith [sq_nonneg x]
  have h3 : 0 ≤ η * C / (1 + C) := by positivity
  have h4 : 0 < 1 / (1 + x ^ 2) := by positivity
  nlinarith

theorem noise_mono (η C : ℝ) (hη : 0 ≤ η) (hC : 0 ≤ C) {x y : ℝ}
    (hx : 0 ≤ x) (h : x ≤ y) : noise η C x ≤ noise η C y := by
  unfold noise
  have : 1 / (1 + y ^ 2) ≤ 1 / (1 + x ^ 2) := by
    apply one_div_le_one_div_of_le (by positivity); nlinarith
  have hc : 0 ≤ η * C / (1 + C) := by positivity
  nlinarith

end Weft.Squeezing
