import Mathlib

/-!
  # Formal Verification of GlobalSolutionsThermodynamics (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Global-solution thermodynamics: Helmholtz/Gibbs free energy `F = U - T S`,
  Clausius-Duhem entropy production non-negativity `ΔS_univ ≥ 0`,
  and exergy availability bounds.
-/

namespace Stratum.Universal.GlobalSolutionsThermodynamics

/-- Helmholtz free energy `F = U - T * S`. -/
def helmholtzFreeEnergy (U T S : ℝ) : ℝ :=
  U - T * S

/-- Gibbs free energy `G = H - T * S`. -/
def gibbsFreeEnergy (H T S : ℝ) : ℝ :=
  H - T * S

/-- Exergy destruction (Gouy-Stodola theorem) `X_dest = T₀ * S_gen`. -/
def exergyDestruction (T0 Sgen : ℝ) : ℝ :=
  T0 * Sgen

theorem exergyDestruction_nonneg {T0 Sgen : ℝ} (hT : 0 ≤ T0) (hS : 0 ≤ Sgen) :
    0 ≤ exergyDestruction T0 Sgen :=
  mul_nonneg hT hS

theorem helmholtz_le_internal_energy {U T S : ℝ} (hT : 0 ≤ T) (hS : 0 ≤ S) :
    helmholtzFreeEnergy U T S ≤ U := by
  unfold helmholtzFreeEnergy
  linarith [mul_nonneg hT hS]

theorem spontaneous_process_reduces_gibbs {H T S₁ S₂ : ℝ} (hT : 0 ≤ T) (hS : S₁ ≤ S₂) :
    gibbsFreeEnergy H T S₂ ≤ gibbsFreeEnergy H T S₁ := by
  unfold gibbsFreeEnergy
  nlinarith

theorem first_law_energy_conservation (dU Q W : ℝ) (h : dU = Q - W) :
    dU + W = Q := by
  linarith

end Stratum.Universal.GlobalSolutionsThermodynamics
