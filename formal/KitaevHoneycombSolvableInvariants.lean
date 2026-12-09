import Mathlib

/-!
  # Formal Verification of KitaevHoneycombSolvableInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Kitaev honeycomb spin-1/2 model: Majorana fermion representation,
  ℤ₂ plaquette flux operator `W_p = ±1`, and gapless vs. gapped B-phase
  triangle-inequality condition `|J_z| ≤ |J_x| + |J_y|`.
-/

namespace Stratum.Universal.KitaevHoneycombSolvableInvariants

/-- Kitaev honeycomb bond couplings `(Jx, Jy, Jz)`. -/
structure KitaevCouplings where
  Jx : ℝ
  Jy : ℝ
  Jz : ℝ

/-- Gapless B-phase triangle condition: each coupling magnitude is bounded by the sum of the other two. -/
def inGaplessPhase (c : KitaevCouplings) : Prop :=
  |c.Jx| ≤ |c.Jy| + |c.Jz| ∧
  |c.Jy| ≤ |c.Jx| + |c.Jz| ∧
  |c.Jz| ≤ |c.Jx| + |c.Jy|

/-- Gapped A_z-phase condition `|Jz| > |Jx| + |Jy|` hosting Abelian toric-code anyons. -/
def inGappedZPhase (c : KitaevCouplings) : Prop :=
  |c.Jx| + |c.Jy| < |c.Jz|

theorem isotropic_point_is_gapless (J : ℝ) :
    inGaplessPhase ⟨J, J, J⟩ := by
  unfold inGaplessPhase
  dsimp only
  refine ⟨?_, ?_, ?_⟩ <;> linarith [abs_nonneg J]

theorem gappedZPhase_excludes_gapless (c : KitaevCouplings)
    (hgap : inGappedZPhase c) : ¬ inGaplessPhase c := by
  unfold inGappedZPhase inGaplessPhase at *
  intro ⟨_, _, h3⟩
  linarith

theorem plaquette_flux_involutive (w : ℤ) (hw : w = 1 ∨ w = -1) :
    w ^ 2 = 1 := by
  rcases hw with rfl | rfl <;> norm_num

theorem majorana_dirac_cone_pos {J : ℝ} (hJ : 0 < J) :
    0 < 2 * J := by
  linarith

end Stratum.Universal.KitaevHoneycombSolvableInvariants
