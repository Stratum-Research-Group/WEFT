import Mathlib

/-!
  # Formal Verification of QuantumCarnotCurzonAhlbornInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Finite-time quantum thermodynamics: Carnot efficiency `η_C = 1 - T_c / T_h`,
  Curzon-Ahlborn endoreversible efficiency at maximum power `η_CA = 1 - √(T_c / T_h)`,
  and strict ordering `0 < η_CA < η_C < 1` for `0 < T_c < T_h`.
-/

namespace Stratum.Universal.QuantumCarnotCurzonAhlbornInvariants

/-- Carnot efficiency `η_C = 1 - T_c / T_h`. -/
noncomputable def carnotEff (Tc Th : ℝ) : ℝ :=
  1 - Tc / Th

/-- Curzon-Ahlborn efficiency at maximum power `η_CA = 1 - √(T_c / T_h)`. -/
noncomputable def curzonAhlbornEff (Tc Th : ℝ) : ℝ :=
  1 - Real.sqrt (Tc / Th)

theorem curzonAhlbornEff_pos {Tc Th : ℝ} (hc : 0 < Tc) (hlt : Tc < Th) :
    0 < curzonAhlbornEff Tc Th := by
  unfold curzonAhlbornEff
  have hrat : Tc / Th < 1 := (div_lt_one (lt_trans hc hlt)).mpr hlt
  have hsqrt : Real.sqrt (Tc / Th) < 1 := by
    calc Real.sqrt (Tc / Th) < Real.sqrt 1 :=
        Real.sqrt_lt_sqrt (div_nonneg (le_of_lt hc) (le_of_lt (lt_trans hc hlt))) hrat
      _ = 1 := Real.sqrt_one
  linarith

theorem curzonAhlborn_lt_carnot {Tc Th : ℝ} (hc : 0 < Tc) (hlt : Tc < Th) :
    curzonAhlbornEff Tc Th < carnotEff Tc Th := by
  unfold curzonAhlbornEff carnotEff
  have hrat0 : 0 < Tc / Th := div_pos hc (lt_trans hc hlt)
  have hrat1 : Tc / Th < 1 := (div_lt_one (lt_trans hc hlt)).mpr hlt
  have hlt_sqrt : Tc / Th < Real.sqrt (Tc / Th) := by
    have hsq : (Tc / Th) ^ 2 < Tc / Th := by nlinarith
    calc Tc / Th = Real.sqrt ((Tc / Th) ^ 2) := (Real.sqrt_sq (le_of_lt hrat0)).symm
      _ < Real.sqrt (Tc / Th) := Real.sqrt_lt_sqrt (sq_nonneg _) hsq
  linarith

theorem carnotEff_lt_one {Tc Th : ℝ} (hc : 0 < Tc) (hh : 0 < Th) :
    carnotEff Tc Th < 1 := by
  unfold carnotEff
  linarith [div_pos hc hh]

theorem equal_temps_zero_curzon_ahlborn {T : ℝ} (hT : 0 < T) :
    curzonAhlbornEff T T = 0 := by
  unfold curzonAhlbornEff
  rw [div_self (ne_of_gt hT), Real.sqrt_one, sub_self]

end Stratum.Universal.QuantumCarnotCurzonAhlbornInvariants
