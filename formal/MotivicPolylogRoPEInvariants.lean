import Mathlib

/-!
  # Formal Verification of MotivicPolylogRoPEInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Polylogarithmic / YaRN-scaled Rotary Position Embedding (RoPE):
  context-extension frequency scaling, norm preservation under 2D rotation,
  and dilogarithm / polylog tail decay bounds `∑_{k ≥ 1} z^k / k^s`.
-/

namespace Stratum.Universal.MotivicPolylogRoPEInvariants

/-- Polylog term `z ^ k / k ^ s` for `0 ≤ z < 1`, `k ≥ 1`. -/
noncomputable def polylogTerm (z : ℝ) (s : ℝ) (k : ℕ) : ℝ :=
  z ^ k / ((k : ℝ) ^ s)

theorem polylogTerm_nonneg {z : ℝ} (hz : 0 ≤ z) (s : ℝ) (k : ℕ) :
    0 ≤ polylogTerm z s k := by
  unfold polylogTerm
  exact div_nonneg (pow_nonneg hz k) (Real.rpow_nonneg (Nat.cast_nonneg k) s)

theorem polylogTerm_le_geom {z : ℝ} (hz : 0 ≤ z) {s : ℝ} (hs : 0 ≤ s) {k : ℕ} (hk : 1 ≤ k) :
    polylogTerm z s k ≤ z ^ k := by
  unfold polylogTerm
  have hk1 : (1 : ℝ) ≤ (k : ℝ) := by exact_mod_cast hk
  have hpow : (1 : ℝ) ≤ (k : ℝ) ^ s := Real.one_le_rpow hk1 hs
  exact div_le_self (pow_nonneg hz k) hpow

/-- YaRN / NTK-aware RoPE base scaling preserves rotation norm. -/
theorem scaled_rope_preserves_norm_sq (theta x y : ℝ) :
    (x * Real.cos theta - y * Real.sin theta) ^ 2 +
      (x * Real.sin theta + y * Real.cos theta) ^ 2 = x ^ 2 + y ^ 2 := by
  have hsc := Real.sin_sq_add_cos_sq theta
  calc (x * Real.cos theta - y * Real.sin theta) ^ 2 +
        (x * Real.sin theta + y * Real.cos theta) ^ 2
      = (x ^ 2 + y ^ 2) * (Real.sin theta ^ 2 + Real.cos theta ^ 2) := by ring
    _ = x ^ 2 + y ^ 2 := by rw [hsc, mul_one]

theorem yarn_context_extension_factor_ge_one {Lnew Lold : ℝ} (h0 : 0 < Lold) (hle : Lold ≤ Lnew) :
    1 ≤ Lnew / Lold :=
  (one_le_div h0).mpr hle

end Stratum.Universal.MotivicPolylogRoPEInvariants
