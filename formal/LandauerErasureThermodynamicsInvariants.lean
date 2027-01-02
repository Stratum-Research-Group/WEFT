import Mathlib

/-!
  # Formal Verification of LandauerErasureThermodynamicsInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Landauer's principle for irreversible bit erasure:
  minimum dissipated heat `Q ≥ k_B T ln 2` per bit, `N`-bit erasure scaling,
  and reversible-logic zero-erasure lower bound.
-/

namespace Stratum.Universal.LandauerErasureThermodynamicsInvariants

/-- Minimum Landauer erasure heat for `nBits : ℕ` bits at temperature `T`:
    `Q_min = nBits * k_B * T * ln 2`. -/
noncomputable def landauerHeatBound (nBits : ℕ) (kB T : ℝ) : ℝ :=
  (nBits : ℝ) * kB * T * Real.log 2

theorem landauerHeatBound_pos {nBits : ℕ} (hn : 0 < nBits) {kB T : ℝ}
    (hk : 0 < kB) (hT : 0 < T) :
    0 < landauerHeatBound nBits kB T := by
  unfold landauerHeatBound
  have hn_pos : (0 : ℝ) < nBits := by exact_mod_cast hn
  exact mul_pos (mul_pos (mul_pos hn_pos hk) hT) (Real.log_pos (by norm_num))

theorem landauerHeatBound_additive (n₁ n₂ : ℕ) (kB T : ℝ) :
    landauerHeatBound (n₁ + n₂) kB T =
      landauerHeatBound n₁ kB T + landauerHeatBound n₂ kB T := by
  unfold landauerHeatBound
  push_cast
  ring

theorem reversible_zero_erasure_zero_heat (kB T : ℝ) :
    landauerHeatBound 0 kB T = 0 := by
  unfold landauerHeatBound
  simp

theorem landauer_second_law_entropy_production {kB T Q : ℝ}
    (hk : 0 < kB) (hT : 0 < T) (hlandauer : kB * T * Real.log 2 ≤ Q) :
    Real.log 2 ≤ Q / (kB * T) := by
  rw [le_div_iff₀ (mul_pos hk hT)]
  linarith

end Stratum.Universal.LandauerErasureThermodynamicsInvariants
