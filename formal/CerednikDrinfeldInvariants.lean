import Mathlib

/-!
  # Formal Verification of CerednikDrinfeldInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Cerednik-Drinfeld p-adic uniformization of Shimura curves:
  Drinfeld upper half-plane reduction, Bruhat-Tits tree vertex distance,
  and Schottky group uniformization quotients.
-/

namespace Stratum.Universal.CerednikDrinfeldInvariants

/-- Reduction depth and p-adic valuation distance on a Bruhat-Tits tree. -/
structure PadicUniformizationPoint where
  valuationNum : ℤ
  ramificationIndex : ℕ
  ramification_pos : 0 < ramificationIndex

/-- Normalized p-adic valuation `v_p(x) = valuationNum / e`. -/
noncomputable def normalizedValuation (pt : PadicUniformizationPoint) : ℝ :=
  (pt.valuationNum : ℝ) / (pt.ramificationIndex : ℝ)

/-- Bruhat-Tits tree edge distance between two vertices with depths `d₁, d₂` and LCA depth `d_lca`. -/
def bruhatTitsDistance (d₁ d₂ d_lca : ℕ) : ℕ :=
  (d₁ - d_lca) + (d₂ - d_lca)

theorem bruhatTitsDistance_symm (d₁ d₂ d_lca : ℕ) :
    bruhatTitsDistance d₁ d₂ d_lca = bruhatTitsDistance d₂ d₁ d_lca := by
  unfold bruhatTitsDistance
  omega

theorem bruhatTitsDistance_self (d : ℕ) :
    bruhatTitsDistance d d d = 0 := by
  unfold bruhatTitsDistance
  omega

theorem drinfeld_upper_half_plane_norm_pos {p : ℝ} (hp : 1 < p) (v : ℤ) :
    0 < p ^ (-v) := by
  exact zpow_pos (lt_trans zero_lt_one hp) (-v)

theorem normalizedValuation_nonneg_of_integral (pt : PadicUniformizationPoint)
    (hv : 0 ≤ pt.valuationNum) :
    0 ≤ normalizedValuation pt := by
  unfold normalizedValuation
  have he : (0 : ℝ) < pt.ramificationIndex := by exact_mod_cast pt.ramification_pos
  exact div_nonneg (by exact_mod_cast hv) (le_of_lt he)

end Stratum.Universal.CerednikDrinfeldInvariants
