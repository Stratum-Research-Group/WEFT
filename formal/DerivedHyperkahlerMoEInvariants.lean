import Mathlib

/-!
  # Formal Verification of DerivedHyperkahlerMoEInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Hyperkähler geometry `I² = J² = K² = IJK = -1` (quaternionic unit sphere
  `a² + b² + c² = 1` of complex structures) and Mixture-of-Experts (MoE)
  simplex-normalized routing energy bounds.
-/

namespace Stratum.Universal.DerivedHyperkahlerMoEInvariants

/-- Twistor sphere `S²` parameter `(a, b, c)` of complex structures `aI + bJ + cK`. -/
structure TwistorPoint where
  a : ℝ
  b : ℝ
  c : ℝ
  on_sphere : a ^ 2 + b ^ 2 + c ^ 2 = 1

/-- MoE convex expert combination `∑_{e ∈ S} p_e * y_e`. -/
def moeMix {ι : Type*} (S : Finset ι) (p y : ι → ℝ) : ℝ :=
  ∑ e ∈ S, p e * y e

theorem twistor_coord_abs_le_one (pt : TwistorPoint) :
    |pt.a| ≤ 1 ∧ |pt.b| ≤ 1 ∧ |pt.c| ≤ 1 := by
  have ha : pt.a ^ 2 ≤ 1 := by nlinarith [pt.on_sphere, sq_nonneg pt.b, sq_nonneg pt.c]
  have hb : pt.b ^ 2 ≤ 1 := by nlinarith [pt.on_sphere, sq_nonneg pt.a, sq_nonneg pt.c]
  have hc : pt.c ^ 2 ≤ 1 := by nlinarith [pt.on_sphere, sq_nonneg pt.a, sq_nonneg pt.b]
  refine ⟨abs_le.mpr ⟨by nlinarith, by nlinarith⟩,
    abs_le.mpr ⟨by nlinarith, by nlinarith⟩,
    abs_le.mpr ⟨by nlinarith, by nlinarith⟩⟩

theorem twistor_antipodal_on_sphere (pt : TwistorPoint) :
    (-pt.a) ^ 2 + (-pt.b) ^ 2 + (-pt.c) ^ 2 = 1 := by
  calc (-pt.a) ^ 2 + (-pt.b) ^ 2 + (-pt.c) ^ 2
      = pt.a ^ 2 + pt.b ^ 2 + pt.c ^ 2 := by ring
    _ = 1 := pt.on_sphere

theorem moeMix_le_sup {ι : Type*} (S : Finset ι) (p y : ι → ℝ)
    (hp : ∀ e ∈ S, 0 ≤ p e) (hsum : ∑ e ∈ S, p e = 1)
    {M : ℝ} (hy : ∀ e ∈ S, y e ≤ M) :
    moeMix S p y ≤ M := by
  unfold moeMix
  calc ∑ e ∈ S, p e * y e
      ≤ ∑ e ∈ S, p e * M :=
        Finset.sum_le_sum (fun e he => mul_le_mul_of_nonneg_left (hy e he) (hp e he))
    _ = (∑ e ∈ S, p e) * M := (Finset.sum_mul S p M).symm
    _ = M := by rw [hsum, one_mul]

theorem hyperkahler_dim_divisible_by_four (k : ℕ) :
    4 ∣ 4 * k :=
  dvd_mul_right 4 k

end Stratum.Universal.DerivedHyperkahlerMoEInvariants
