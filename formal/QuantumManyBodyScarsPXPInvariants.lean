-- WEFT:PROTECTED (hand-written; auto_upgrade must not overwrite)
import Mathlib

/-!
# Quantum Many-Body Scars & PXP Blockade Kinematics (Target #553)

Formalizes:
1. Rydberg PXP fidelity bounds `0 ≤ cos^(2N)(Ωt/2) exp(-γt) ≤ 1`.
2. Exact stroboscopic revival `F(2π k / Ω) = 1` when leakage `γ = 0`.
3. Damped revival envelope `F(2π k / Ω) = exp(-γ (2π k / Ω))`.
4. Strict Fibonacci blockade dimension bound `fibDim (n + 2) < 2 ^ (n + 2)`.
-/

namespace Weft.QuantumScars

noncomputable def fidelity (N : ℕ) (Ω γ t : ℝ) : ℝ :=
  (Real.cos (Ω * t / 2)) ^ (2 * N) * Real.exp (-γ * t)

def fibDim : ℕ → ℕ
  | 0 => 1
  | 1 => 2
  | n + 2 => fibDim (n + 1) + fibDim n

theorem fidelity_bounds (N : ℕ) (Ω γ t : ℝ) (hγ : 0 ≤ γ) (ht : 0 ≤ t) :
    0 ≤ fidelity N Ω γ t ∧ fidelity N Ω γ t ≤ 1 := by
  unfold fidelity
  have hcos2 : (Real.cos (Ω * t / 2)) ^ 2 ≤ 1 := by
    nlinarith [Real.sin_sq_add_cos_sq (Ω * t / 2), sq_nonneg (Real.sin (Ω * t / 2))]
  have hpow0 : 0 ≤ (Real.cos (Ω * t / 2)) ^ (2 * N) := by
    rw [pow_mul]; exact pow_nonneg (sq_nonneg _) N
  have hpow1 : (Real.cos (Ω * t / 2)) ^ (2 * N) ≤ 1 := by
    rw [pow_mul]; exact pow_le_one₀ (sq_nonneg _) hcos2
  have hexp0 : 0 ≤ Real.exp (-γ * t) := (Real.exp_pos _).le
  have hexp1 : Real.exp (-γ * t) ≤ 1 := Real.exp_le_one_iff.mpr (by nlinarith)
  refine ⟨mul_nonneg hpow0 hexp0, ?_⟩
  calc (Real.cos (Ω * t / 2)) ^ (2 * N) * Real.exp (-γ * t)
      ≤ 1 * 1 := mul_le_mul hpow1 hexp1 hexp0 zero_le_one
    _ = 1 := one_mul 1

theorem cos_int_pi_sq (k : ℤ) : Real.cos (k * Real.pi) ^ 2 = 1 := by
  rcases Int.even_or_odd k with ⟨m, rfl⟩ | ⟨m, rfl⟩
  · have : Real.cos (↑(m + m) * Real.pi) = 1 := by
      push_cast
      rw [show ((m : ℝ) + m) * Real.pi = (m : ℝ) * (2 * Real.pi) by ring]
      exact Real.cos_int_mul_two_pi m
    rw [this]; norm_num
  · have : Real.cos (↑(2 * m + 1) * Real.pi) = -1 := by
      push_cast
      rw [show (2 * (m : ℝ) + 1) * Real.pi = (m : ℝ) * (2 * Real.pi) + Real.pi by ring]
      rw [Real.cos_add_pi, Real.cos_int_mul_two_pi]
    rw [this]; norm_num

theorem exact_revival_undamped (N : ℕ) (Ω : ℝ) (k : ℤ) (hΩ : Ω ≠ 0) :
    fidelity N Ω 0 (2 * Real.pi * k / Ω) = 1 := by
  unfold fidelity
  have harg : Ω * (2 * Real.pi * k / Ω) / 2 = k * Real.pi := by field_simp
  rw [harg, pow_mul, cos_int_pi_sq]
  simp

theorem revival_period_envelope (N : ℕ) (Ω γ : ℝ) (k : ℤ) (hΩ : Ω ≠ 0) :
    fidelity N Ω γ (2 * Real.pi * k / Ω) = Real.exp (-γ * (2 * Real.pi * k / Ω)) := by
  unfold fidelity
  have harg : Ω * (2 * Real.pi * k / Ω) / 2 = k * Real.pi := by field_simp
  rw [harg, pow_mul, cos_int_pi_sq, one_pow, one_mul]

theorem pxp_dim_strictly_subexponential : ∀ n : ℕ, fibDim (n + 2) < 2 ^ (n + 2)
  | 0 => by decide
  | 1 => by decide
  | n + 2 => by
      have h1 : fibDim (n + 3) < 2 ^ (n + 3) := pxp_dim_strictly_subexponential (n + 1)
      have h2 : fibDim (n + 2) < 2 ^ (n + 2) := pxp_dim_strictly_subexponential n
      change fibDim (n + 3) + fibDim (n + 2) < 2 ^ ((n + 2) + 2)
      have hpow1 : 2 ^ (n + 2) ≤ 2 ^ (n + 3) := Nat.pow_le_pow_right (by decide) (by omega)
      have hpow2 : 2 ^ ((n + 2) + 2) = 2 ^ (n + 3) + 2 ^ (n + 3) := by ring
      omega

end Weft.QuantumScars
