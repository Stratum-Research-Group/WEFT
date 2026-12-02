-- WEFT:PROTECTED (referenced by test or release gate; do not overwrite)
import Mathlib

namespace Weft.Formal.WeightSpaceProgramming

/-- Scale-clamping invariant: clamping any scale s to [lo, hi] with lo ≤ hi
    guarantees lo ≤ max lo (min hi s) ≤ hi. -/
theorem wsp_scale_clamp_bounds (s lo hi : ℝ) (h : lo ≤ hi) :
    lo ≤ max lo (min hi s) ∧ max lo (min hi s) ≤ hi := by
  constructor
  · exact le_max_left lo (min hi s)
  · exact max_le h (min_le_left hi s)

/-- Bounded weight-space perturbation stability:
    If |w' - w| ≤ ε and |x| ≤ M, then |(w' - w) * x| ≤ ε * M. -/
theorem wsp_perturbation_output_bound (w w' x ε M : ℝ)
    (hw : |w' - w| ≤ ε) (hx : |x| ≤ M) (hε : 0 ≤ ε) :
    |(w' - w) * x| ≤ ε * M := by
  rw [abs_mul]
  exact mul_le_mul hw hx (abs_nonneg x) hε

end Weft.Formal.WeightSpaceProgramming
