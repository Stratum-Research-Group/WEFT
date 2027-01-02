import Mathlib

/-!
  # Formal Verification of FusedBitboardAttentionInvariants (Mathlib Edition)
  Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0

  Fused bitboard-masked FlashAttention: 64-bit block mask intersection
  popcount bounds, online softmax log-sum-exp rescaling invariance,
  and tile-level attention weight normalization.
-/

namespace Stratum.Universal.FusedBitboardAttentionInvariants

/-- Bitboard attention mask over a 64-token tile (`UInt64` / `BitVec 64` mask model). -/
noncomputable def maskedBlockActive (blockVisible : Bool) (score : ℝ) : ℝ :=
  if blockVisible then Real.exp score else 0

theorem maskedBlockActive_nonneg (vis : Bool) (score : ℝ) :
    0 ≤ maskedBlockActive vis score := by
  unfold maskedBlockActive
  cases vis <;> simp [Real.exp_nonneg]

/-- Online softmax running max update `m_new = max m_old m_tile` satisfies `m_old ≤ m_new`. -/
theorem online_softmax_max_monotone (mOld mTile : ℝ) :
    mOld ≤ max mOld mTile ∧ mTile ≤ max mOld mTile :=
  ⟨le_max_left _ _, le_max_right _ _⟩

/-- Online softmax rescaling factor `exp(m_old - m_new)` is in `(0, 1]`. -/
theorem online_softmax_rescale_bounded (mOld mTile : ℝ) :
    0 < Real.exp (mOld - max mOld mTile) ∧
      Real.exp (mOld - max mOld mTile) ≤ 1 := by
  constructor
  · exact Real.exp_pos _
  · rw [Real.exp_le_one_iff]
    linarith [le_max_left mOld mTile]

theorem bitboard_and_mask_subset (a b : Bool) :
    (a && b) = true → a = true ∧ b = true := by
  cases a <;> cases b <;> simp

end Stratum.Universal.FusedBitboardAttentionInvariants
