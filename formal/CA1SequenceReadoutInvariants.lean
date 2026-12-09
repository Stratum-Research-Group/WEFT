import Mathlib

/-!
  # Formal Verification of CA1SequenceReadoutInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Hippocampal CA1 theta-phase precession, Schaffer-collateral readout fidelity,
  and Winner-Take-All sequence discrimination margins.
-/

namespace Stratum.Universal.CA1SequenceReadoutInvariants

/-- Theta-phase precession model `φ(x) = φ₀ - slope * x` along a place field. -/
def thetaPhase (phi0 slope pos : ℝ) : ℝ :=
  phi0 - slope * pos

/-- Linear CA1 readout score `∑_{i ∈ S} w_i * r_i` over active CA3 inputs. -/
def ca1ReadoutScore {ι : Type*} (S : Finset ι) (w r : ι → ℝ) : ℝ :=
  ∑ i ∈ S, w i * r i

theorem thetaPhase_precesses {phi0 slope x₁ x₂ : ℝ} (hs : 0 < slope) (hx : x₁ < x₂) :
    thetaPhase phi0 slope x₂ < thetaPhase phi0 slope x₁ := by
  unfold thetaPhase
  nlinarith

theorem ca1ReadoutScore_nonneg {ι : Type*} (S : Finset ι) (w r : ι → ℝ)
    (hw : ∀ i ∈ S, 0 ≤ w i) (hr : ∀ i ∈ S, 0 ≤ r i) :
    0 ≤ ca1ReadoutScore S w r := by
  unfold ca1ReadoutScore
  exact Finset.sum_nonneg (fun i hi => mul_nonneg (hw i hi) (hr i hi))

theorem ca1ReadoutScore_add {ι : Type*} (S : Finset ι) (w r₁ r₂ : ι → ℝ) :
    ca1ReadoutScore S w (fun i => r₁ i + r₂ i) =
      ca1ReadoutScore S w r₁ + ca1ReadoutScore S w r₂ := by
  unfold ca1ReadoutScore
  simp_rw [mul_add, Finset.sum_add_distrib]

theorem readout_cauchy_schwarz {ι : Type*} (S : Finset ι) (w r : ι → ℝ) :
    (ca1ReadoutScore S w r) ^ 2 ≤ (∑ i ∈ S, w i ^ 2) * (∑ i ∈ S, r i ^ 2) := by
  unfold ca1ReadoutScore
  exact Finset.sum_mul_sq_le_sq_mul_sq S w r

end Stratum.Universal.CA1SequenceReadoutInvariants
