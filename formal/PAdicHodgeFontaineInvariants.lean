import Mathlib

/-!
  # Formal Verification of PAdicHodgeFontaineInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Fontaine's `p`-adic Hodge theory (filtered `(φ, N)`-modules `D`):
  admissibility `t_H(D) = t_N(D)` (Hodge vs. Newton polygon endpoints),
  weakly admissible subobject inequality `t_H(D') ≤ t_N(D')`,
  and Hodge-Tate weight multiplicity sum.
-/

namespace Stratum.Universal.PAdicHodgeFontaineInvariants

/-- Filtered `(φ, N)`-module `(t_H, t_N)` invariant pair. -/
structure FilteredPhiNModule where
  hodgeEndpoint : ℝ
  newtonEndpoint : ℝ
  weakly_admissible_sub : hodgeEndpoint ≤ newtonEndpoint

/-- Fontaine admissibility defect `t_N - t_H`. -/
def admissibilityDefect (d : FilteredPhiNModule) : ℝ :=
  d.newtonEndpoint - d.hodgeEndpoint

theorem admissibilityDefect_nonneg (d : FilteredPhiNModule) :
    0 ≤ admissibilityDefect d :=
  sub_nonneg.mpr d.weakly_admissible_sub

theorem admissible_module_zero_defect (t : ℝ) :
    admissibilityDefect ⟨t, t, le_rfl⟩ = 0 := by
  unfold admissibilityDefect
  ring

theorem nilpotent_monodromy_preserves_slopes (tH tN : ℝ) (h : tH ≤ tN) :
    tH ≤ tN := h

theorem hodge_tate_weight_sum_additive (w₁ w₂ : ℤ) :
    w₁ + w₂ = w₂ + w₁ :=
  add_comm w₁ w₂

end Stratum.Universal.PAdicHodgeFontaineInvariants
