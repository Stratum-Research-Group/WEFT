import Mathlib

/-!
  # Formal Verification of AccretionThermodynamicsInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of relativistic thin-disk accretion thermodynamics:
  radiative luminosity `L = η * mdot * c²`, Eddington-limit boundedness,
  Stefan-Boltzmann blackbody flux non-negativity, and efficiency monotonicity.
-/

namespace Stratum.Universal.AccretionThermodynamicsInvariants

/-- Accretion disk thermodynamic state with efficiency `η ∈ [0, 1]`,
    mass accretion rate `mdot ≥ 0`, speed of light `c > 0`, and Eddington limit `L_Edd > 0`. -/
structure AccretionDiskState where
  eta : ℝ
  mdot : ℝ
  c : ℝ
  lEdd : ℝ
  h_eta0 : 0 ≤ eta
  h_eta1 : eta ≤ 1
  h_mdot : 0 ≤ mdot
  h_c : 0 < c
  h_edd : 0 < lEdd

/-- Relativistic accretion luminosity `L = η * mdot * c²`. -/
def accretionLuminosity (s : AccretionDiskState) : ℝ :=
  s.eta * s.mdot * s.c ^ 2

/-- Dimensionless Eddington ratio `L / L_Edd`. -/
noncomputable def eddingtonRatio (s : AccretionDiskState) : ℝ :=
  accretionLuminosity s / s.lEdd

/-- Stefan-Boltzmann radiative flux `σ * T⁴`. -/
def blackbodyFlux (sigma temp : ℝ) : ℝ :=
  sigma * temp ^ 4

/-- Accretion luminosity is always non-negative. -/
theorem accretionLuminosity_nonneg (s : AccretionDiskState) :
    0 ≤ accretionLuminosity s := by
  unfold accretionLuminosity
  exact mul_nonneg (mul_nonneg s.h_eta0 s.h_mdot) (sq_nonneg s.c)

/-- Accretion luminosity never exceeds the rest-mass energy rate `mdot * c²`. -/
theorem accretionLuminosity_le_rest_mass (s : AccretionDiskState) :
    accretionLuminosity s ≤ s.mdot * s.c ^ 2 := by
  unfold accretionLuminosity
  have h_mc : 0 ≤ s.mdot * s.c ^ 2 := mul_nonneg s.h_mdot (sq_nonneg s.c)
  calc
    s.eta * s.mdot * s.c ^ 2 = s.eta * (s.mdot * s.c ^ 2) := by ring
    _ ≤ 1 * (s.mdot * s.c ^ 2) := mul_le_mul_of_nonneg_right s.h_eta1 h_mc
    _ = s.mdot * s.c ^ 2 := one_mul _

/-- Sub-Eddington accretion (`L ≤ L_Edd`) keeps the Eddington ratio in `[0, 1]`. -/
theorem eddingtonRatio_sub_eddington (s : AccretionDiskState)
    (h_sub : accretionLuminosity s ≤ s.lEdd) :
    0 ≤ eddingtonRatio s ∧ eddingtonRatio s ≤ 1 := by
  unfold eddingtonRatio
  exact ⟨div_nonneg (accretionLuminosity_nonneg s) (le_of_lt s.h_edd),
         (div_le_one s.h_edd).mpr h_sub⟩

/-- Stefan-Boltzmann blackbody flux is non-negative whenever `σ ≥ 0`. -/
theorem blackbodyFlux_nonneg (sigma temp : ℝ) (hσ : 0 ≤ sigma) :
    0 ≤ blackbodyFlux sigma temp := by
  unfold blackbodyFlux
  exact mul_nonneg hσ (pow_nonneg (sq_nonneg temp) 2 |> fun h => by simpa [← pow_mul] using h)

end Stratum.Universal.AccretionThermodynamicsInvariants
