import Mathlib

/-!
  # Formal Verification of AmygdalarConditioningInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of basolateral/central amygdala (BLA/CeA)
  fear conditioning and extinction: associative LTP monotonicity, CeA
  extinction suppression, non-negative safety floor, and bounded BLA weights.
-/

namespace Stratum.Universal.AmygdalarConditioningInvariants

/-- Saturated BLA associative LTP update `min wMax (w + η)`. -/
def blaLTPUpdate (w wMax η : ℝ) : ℝ :=
  min wMax (w + η)

/-- Extinction-gated CeA fear output `max 0 (cea - inh)`. -/
def ceaExtinctionGated (cea inh : ℝ) : ℝ :=
  max 0 (cea - inh)

/-- Clamped BLA synaptic weight in `[wMin, wMax]`. -/
def clampBLAWeight (wMin wMax w : ℝ) : ℝ :=
  max wMin (min wMax w)

/-- Associative LTP with `η ≥ 0` never decreases BLA weight when `w ≤ wMax`. -/
theorem bla_associative_ltp_monotonic (w wMax η : ℝ)
    (hw : w ≤ wMax) (hη : 0 ≤ η) :
    w ≤ blaLTPUpdate w wMax η := by
  unfold blaLTPUpdate
  exact le_min hw (by linarith)

/-- Extinction inhibition (`inh ≥ 0`) suppresses CeA output relative to uninhibited `max 0 cea`. -/
theorem cea_extinction_suppression (cea inh : ℝ) (h_inh : 0 ≤ inh) :
    ceaExtinctionGated cea inh ≤ max 0 cea := by
  unfold ceaExtinctionGated
  exact max_le_max_left 0 (by linarith)

/-- Extinction-gated CeA fear output never drops below the `0` safety floor. -/
theorem extinction_safety_floor (cea inh : ℝ) :
    0 ≤ ceaExtinctionGated cea inh := by
  unfold ceaExtinctionGated
  exact le_max_left 0 (cea - inh)

/-- Clamped BLA synaptic weights always remain within `[wMin, wMax]`. -/
theorem bla_weight_in_bounds (wMin wMax w : ℝ) (h_range : wMin ≤ wMax) :
    wMin ≤ clampBLAWeight wMin wMax w ∧ clampBLAWeight wMin wMax w ≤ wMax := by
  unfold clampBLAWeight
  exact ⟨le_max_left wMin (min wMax w), max_le h_range (min_le_left wMax w)⟩

end Stratum.Universal.AmygdalarConditioningInvariants
