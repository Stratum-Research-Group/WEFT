import Mathlib

/-!
  # Formal Verification of FleetDispatchInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Domain-specific formalization of multi-node fleet dispatch:
  VRAM capacity admission guards, monotonic memory accounting, and
  conservation of free capacity after request placement.
-/

namespace Stratum.Universal.FleetDispatchInvariants

/-- Incoming inference/expert dispatch request with VRAM footprint. -/
structure DispatchRequest where
  requestId : ℕ
  expertId : ℕ
  tokens : ℕ
  vramMB : ℕ

/-- Fleet execution node tracking total and currently allocated VRAM. -/
structure FleetNode where
  capacityMB : ℕ
  usedMB : ℕ
  h_cap : usedMB ≤ capacityMB

/-- Admission predicate: request fits within remaining node VRAM capacity. -/
def canDispatch (node : FleetNode) (req : DispatchRequest) : Bool :=
  decide (node.usedMB + req.vramMB ≤ node.capacityMB)

/-- Place an admitted request onto `node`, updating allocated VRAM. -/
def dispatchRequest (node : FleetNode) (req : DispatchRequest)
    (h_fit : canDispatch node req = true) : FleetNode where
  capacityMB := node.capacityMB
  usedMB := node.usedMB + req.vramMB
  h_cap := by
    unfold canDispatch at h_fit
    exact decide_eq_true_eq.mp h_fit

/-- Admitted dispatch always preserves `usedMB ≤ capacityMB`. -/
theorem dispatch_preserves_capacity (node : FleetNode) (req : DispatchRequest)
    (h_fit : canDispatch node req = true) :
    (dispatchRequest node req h_fit).usedMB ≤ node.capacityMB :=
  (dispatchRequest node req h_fit).h_cap

/-- Dispatching a request never decreases allocated node VRAM. -/
theorem dispatch_monotonic_used (node : FleetNode) (req : DispatchRequest)
    (h_fit : canDispatch node req = true) :
    node.usedMB ≤ (dispatchRequest node req h_fit).usedMB :=
  Nat.le_add_right node.usedMB req.vramMB

/-- Free VRAM decreases by exactly `req.vramMB` upon dispatch. -/
theorem dispatch_free_conserves (node : FleetNode) (req : DispatchRequest)
    (h_fit : canDispatch node req = true) :
    (node.capacityMB - (dispatchRequest node req h_fit).usedMB) + req.vramMB =
      node.capacityMB - node.usedMB := by
  have h_after := dispatch_preserves_capacity node req h_fit
  have h_before := node.h_cap
  dsimp only [dispatchRequest] at h_after ⊢
  omega

end Stratum.Universal.FleetDispatchInvariants
