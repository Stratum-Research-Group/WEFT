import Mathlib

/-!
  # Formal Verification of JaynesCummingsVacuumRabiInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Jaynes-Cummings cavity QED model: `n`-photon Rabi splitting
  `Ω_n = √(Δ² + 4 g² (n + 1))`, vacuum Rabi splitting `2 g` at resonance,
  and dressed-state eigenvalue gap positivity.
-/

namespace Stratum.Universal.JaynesCummingsVacuumRabiInvariants

/-- Generalized `n`-photon Rabi frequency `Ω_n = √(Δ² + 4 g² (n + 1))`. -/
noncomputable def generalizedRabiFreq (delta g : ℝ) (n : ℕ) : ℝ :=
  Real.sqrt (delta ^ 2 + 4 * g ^ 2 * ((n : ℝ) + 1))

theorem vacuum_rabi_splitting_resonant {g : ℝ} (hg : 0 ≤ g) :
    generalizedRabiFreq 0 g 0 = 2 * g := by
  unfold generalizedRabiFreq
  simp only [Nat.cast_zero, zero_add, mul_one, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true,
    zero_pow, zero_add]
  have hsq : 4 * g ^ 2 = (2 * g) ^ 2 := by ring
  rw [hsq, Real.sqrt_sq (by linarith)]

theorem generalizedRabiFreq_pos {delta g : ℝ} (hg : g ≠ 0) (n : ℕ) :
    0 < generalizedRabiFreq delta g n := by
  unfold generalizedRabiFreq
  apply Real.sqrt_pos.mpr
  have hg2 : 0 < g ^ 2 := sq_pos_of_ne_zero hg
  have hn : (0 : ℝ) < (n : ℝ) + 1 := by positivity
  nlinarith [sq_nonneg delta]

theorem generalizedRabiFreq_ge_detuning (delta g : ℝ) (n : ℕ) :
    |delta| ≤ generalizedRabiFreq delta g n := by
  unfold generalizedRabiFreq
  have hle : delta ^ 2 ≤ delta ^ 2 + 4 * g ^ 2 * ((n : ℝ) + 1) :=
    le_add_of_nonneg_right (by positivity)
  calc |delta| = Real.sqrt (delta ^ 2) := (Real.sqrt_sq_eq_abs delta).symm
    _ ≤ Real.sqrt (delta ^ 2 + 4 * g ^ 2 * ((n : ℝ) + 1)) := Real.sqrt_le_sqrt hle

theorem rabi_splitting_grows_with_photons (delta g : ℝ) {n₁ n₂ : ℕ} (hn : n₁ ≤ n₂) :
    generalizedRabiFreq delta g n₁ ≤ generalizedRabiFreq delta g n₂ := by
  unfold generalizedRabiFreq
  apply Real.sqrt_le_sqrt
  have hle : (n₁ : ℝ) + 1 ≤ (n₂ : ℝ) + 1 := by exact_mod_cast Nat.succ_le_succ hn
  have hg : 0 ≤ 4 * g ^ 2 := by positivity
  nlinarith

end Stratum.Universal.JaynesCummingsVacuumRabiInvariants
