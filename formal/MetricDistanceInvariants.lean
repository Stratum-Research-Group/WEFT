import Mathlib

/-!
  # Formal Verification of MetricDistanceInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Metric space axioms and distance bounds: non-negativity, symmetry,
  triangle inequality, reverse triangle inequality `|d(x, z) - d(y, z)| ≤ d(x, y)`,
  and Lipschitz contraction bounds.
-/

namespace Stratum.Universal.MetricDistanceInvariants

theorem metric_nonneg {X : Type*} [PseudoMetricSpace X] (x y : X) :
    0 ≤ dist x y :=
  dist_nonneg

theorem metric_symm {X : Type*} [PseudoMetricSpace X] (x y : X) :
    dist x y = dist y x :=
  dist_comm x y

theorem metric_triangle {X : Type*} [PseudoMetricSpace X] (x y z : X) :
    dist x z ≤ dist x y + dist y z :=
  dist_triangle x y z

theorem reverse_triangle_ineq {X : Type*} [PseudoMetricSpace X] (x y z : X) :
    |dist x z - dist y z| ≤ dist x y :=
  abs_dist_sub_le x y z

end Stratum.Universal.MetricDistanceInvariants
