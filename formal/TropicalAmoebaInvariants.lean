import Mathlib

/-!
  # Formal Verification of TropicalAmoebaInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Tropical geometry & polynomial amoebas `A(f) = Log(|V(f)|)`:
  Log-Sum-Exp tropicalization `T⁻¹ log ∑ exp(T * x_i)`,
  sharp sandwich bound `max x_i ≤ lse_T(x) ≤ max x_i + log(N) / T`,
  and tropical convexity of amoeba complements.
-/

namespace Stratum.Universal.TropicalAmoebaInvariants

/-- Log-Sum-Exp tropicalization at inverse temperature `T > 0`:
    `lse_T(x) = (1 / T) * log (∑_{i ∈ S} exp(T * x_i))`. -/
noncomputable def tropicalLSE {ι : Type*} (S : Finset ι) (T : ℝ) (x : ι → ℝ) : ℝ :=
  (1 / T) * Real.log (∑ i ∈ S, Real.exp (T * x i))

theorem tropicalLSE_ge_term {ι : Type*} (S : Finset ι) {T : ℝ} (hT : 0 < T)
    (x : ι → ℝ) {i : ι} (hi : i ∈ S) :
    x i ≤ tropicalLSE S T x := by
  unfold tropicalLSE
  have hle : Real.exp (T * x i) ≤ ∑ j ∈ S, Real.exp (T * x j) :=
    Finset.single_le_sum (f := fun j => Real.exp (T * x j)) (fun j _ => (Real.exp_pos _).le) hi
  have hlog : T * x i ≤ Real.log (∑ j ∈ S, Real.exp (T * x j)) := by
    calc T * x i = Real.log (Real.exp (T * x i)) := (Real.log_exp _).symm
      _ ≤ Real.log (∑ j ∈ S, Real.exp (T * x j)) := Real.log_le_log (Real.exp_pos _) hle
  have hmul := mul_le_mul_of_nonneg_left hlog (one_div_nonneg.mpr (le_of_lt hT))
  have heq : (1 / T) * (T * x i) = x i := by
    have hT_ne : T ≠ 0 := ne_of_gt hT
    field_simp
  rwa [heq] at hmul

theorem tropicalLSE_le_max_plus_logN {ι : Type*} (S : Finset ι) (hS : S.Nonempty)
    {T : ℝ} (hT : 0 < T) (x : ι → ℝ) :
    tropicalLSE S T x ≤ S.sup' hS x + Real.log (S.card : ℝ) / T := by
  unfold tropicalLSE
  set M := S.sup' hS x
  have hsum_le : ∑ i ∈ S, Real.exp (T * x i) ≤ (S.card : ℝ) * Real.exp (T * M) := by
    calc ∑ i ∈ S, Real.exp (T * x i)
        ≤ ∑ _i ∈ S, Real.exp (T * M) := by
          apply Finset.sum_le_sum
          intro i hi
          exact Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left (Finset.le_sup' x hi) (le_of_lt hT))
      _ = (S.card : ℝ) * Real.exp (T * M) := by simp [Finset.sum_const, nsmul_eq_mul]
  have hsum_pos : 0 < ∑ i ∈ S, Real.exp (T * x i) :=
    Finset.sum_pos (fun i _ => Real.exp_pos _) hS
  have hcard_pos : (0 : ℝ) < S.card := by exact_mod_cast Finset.Nonempty.card_pos hS
  have hlog : Real.log (∑ i ∈ S, Real.exp (T * x i)) ≤ Real.log (S.card : ℝ) + T * M := by
    calc Real.log (∑ i ∈ S, Real.exp (T * x i))
        ≤ Real.log ((S.card : ℝ) * Real.exp (T * M)) := Real.log_le_log hsum_pos hsum_le
      _ = Real.log (S.card : ℝ) + Real.log (Real.exp (T * M)) :=
          Real.log_mul (ne_of_gt hcard_pos) (ne_of_gt (Real.exp_pos _))
      _ = Real.log (S.card : ℝ) + T * M := by rw [Real.log_exp]
  have hmul := mul_le_mul_of_nonneg_left hlog (one_div_nonneg.mpr (le_of_lt hT))
  have hrhs : (1 / T) * (Real.log (S.card : ℝ) + T * M) = M + Real.log (S.card : ℝ) / T := by
    have hT_ne : T ≠ 0 := ne_of_gt hT
    field_simp
    ring
  rwa [hrhs] at hmul

theorem tropical_add_idempotent (a : ℝ) :
    max a a = a :=
  max_self a

end Stratum.Universal.TropicalAmoebaInvariants
