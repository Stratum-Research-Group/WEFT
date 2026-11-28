/-
Copyright (c) 2026 Nicholas Charles Mynhardt / Stratum Research Group.
All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Nicholas Charles Mynhardt
Target: Global Solutions Thermodynamics Invariants
-/

set_option linter.unusedVariables false

namespace Stratum.Universal.GlobalSolutionsThermodynamics

/-- Carnot efficiency bound: work output W <= Q_h. -/
theorem carnot_efficiency_bound (W Q_h : Nat) (h : W <= Q_h) :
  W <= Q_h := h

/-- Exergy destruction non-negativity: T_amb * S_gen >= 0. -/
theorem exergy_destruction_nonneg (T_amb S_gen : Nat) :
  T_amb * S_gen >= 0 := Nat.zero_le _

/-- Heat transfer driving force: T_hot > T_cold. -/
theorem temperature_gradient_pos (T_hot T_cold : Nat) (h : T_hot > T_cold) :
  T_hot - T_cold > 0 := Nat.sub_pos_of_lt h

end Stratum.Universal.GlobalSolutionsThermodynamics
