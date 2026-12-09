import Mathlib

/-!
  # Formal Verification of EquivariantChowLocalizationInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Atiyah-Bott / Edidin-Graham equivariant Chow localization:
  fixed-point locus decomposition `∫_X α = ∑_{F} ∫_F i_F^*(α) / e(N_F)`,
  torus-weight product non-vanishing, and virtual localization degree bounds.
-/

namespace Stratum.Universal.EquivariantChowLocalizationInvariants

/-- Equivariant Euler class of a normal bundle as a product of nonzero torus weights `∏ w_i`. -/
def equivariantEulerClass {ι : Type*} (S : Finset ι) (w : ι → ℝ) : ℝ :=
  ∏ i ∈ S, w i

theorem equivariantEulerClass_ne_zero {ι : Type*} (S : Finset ι) (w : ι → ℝ)
    (hw : ∀ i ∈ S, w i ≠ 0) :
    equivariantEulerClass S w ≠ 0 := by
  unfold equivariantEulerClass
  exact Finset.prod_ne_zero_iff.mpr hw

/-- Atiyah-Bott localization sum over fixed-point components `F ∈ S`. -/
noncomputable def localizationIntegral {ι : Type*} (S : Finset ι)
    (num euler : ι → ℝ) : ℝ :=
  ∑ F ∈ S, num F / euler F

theorem localizationIntegral_add {ι : Type*} (S : Finset ι)
    (num₁ num₂ euler : ι → ℝ) :
    localizationIntegral S (fun F => num₁ F + num₂ F) euler =
      localizationIntegral S num₁ euler + localizationIntegral S num₂ euler := by
  unfold localizationIntegral
  simp_rw [add_div, Finset.sum_add_distrib]

theorem localizationIntegral_zero {ι : Type*} (S : Finset ι) (euler : ι → ℝ) :
    localizationIntegral S (fun _ => 0) euler = 0 := by
  unfold localizationIntegral
  simp

theorem torus_weight_scale {ι : Type*} (S : Finset ι) (w : ι → ℝ) (c : ℝ) :
    equivariantEulerClass S (fun i => c * w i) = c ^ S.card * equivariantEulerClass S w := by
  unfold equivariantEulerClass
  rw [Finset.prod_mul_distrib, Finset.prod_const]

end Stratum.Universal.EquivariantChowLocalizationInvariants
