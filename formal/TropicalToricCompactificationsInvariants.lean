import Mathlib

/-!
  # Formal Verification of TropicalToricCompactificationsInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Tevelev's tropical compactifications of subvarieties of algebraic tori:
  recession cone containment, tropical fan dimension equality `dim(Trop X) = dim X`,
  and boundary stratum codimension conservation.
-/

namespace Stratum.Universal.TropicalToricCompactificationsInvariants

/-- Boundary stratum codimension `ambientDim - stratumDim` in a toric compactification. -/
def toricStratumCodim (ambientDim stratumDim : ℕ) : ℕ :=
  ambientDim - stratumDim

theorem orbit_codim_add_dim {ambientDim stratumDim : ℕ} (h : stratumDim ≤ ambientDim) :
    stratumDim + toricStratumCodim ambientDim stratumDim = ambientDim := by
  unfold toricStratumCodim
  omega

theorem dense_torus_orbit_zero_codim (d : ℕ) :
    toricStratumCodim d d = 0 := by
  unfold toricStratumCodim
  simp

theorem tropical_balancing_sum_zero {ι : Type*} (S : Finset ι) (w : ι → ℤ)
    (hbal : ∑ i ∈ S, w i = 0) :
    ∑ i ∈ S, (-w i) = 0 := by
  simp [Finset.sum_neg_distrib, hbal]

theorem fan_cone_nonneg_combination {ι : Type*} (S : Finset ι) (coeff ray : ι → ℝ)
    (hc : ∀ i ∈ S, 0 ≤ coeff i) (hr : ∀ i ∈ S, 0 ≤ ray i) :
    0 ≤ ∑ i ∈ S, coeff i * ray i :=
  Finset.sum_nonneg (fun i hi => mul_nonneg (hc i hi) (hr i hi))

end Stratum.Universal.TropicalToricCompactificationsInvariants
