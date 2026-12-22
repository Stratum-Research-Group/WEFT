# Paper 1: WEFT: Windowed Exponentially-Decayed Factorized Tensor Attention with Formal Machine-Checked Verification

**Stratum Research Group • November 2026**

- **PDF Format:** [paper.pdf](file:///home/akarta/Projects/0.WiP/Weft/papers/1_weft_core_architecture/paper.pdf)
- **LaTeX Source:** [paper.tex](file:///home/akarta/Projects/0.WiP/Weft/papers/1_weft_core_architecture/paper.tex)

## Abstract

Standard Transformers suffer from quadratic computational and memory complexity with respect to context sequence length, resulting in severe bottlenecks when scaling to ultra-long contexts. Linear-attention and recurrent state-space models overcome this limitation with $O(1)$ inference memory, but consistently degrade on high-resolution in-context associative recall tasks. In this paper, we propose **WEFT** (Windowed Exponentially-decayed Factorized Tensor Attention), a hybrid sequence modeling architecture that combines localized sliding-window multi-head attention with a factorized associative linear recurrence. By decoupling history accumulation into a low-rank associative tensor state $S_t  R^H_s × d_h × r$ with learned channel-wise exponential decay $γ  R^d_h$, WEFT keeps a constant-size associative state intended to preserve in-context recall at long horizons while guaranteeing strictly constant $O(1)$ decode memory up to $1,000,000+$ tokens. Furthermore, we provide machine-checked Lean~4 proofs of two discrete results: a scaled-integer recurrence invariant showing the state remains bounded at every step when the decay ratio is below one and the input is bounded, and an exact real-algebra identity permitting the factorised low-rank matvec to be regrouped. These are integer and real-arithmetic statements. They do not establish a continuous real-valued or IEEE-754 floating-point bound on the state norm, nor bitwise equality between the chunked and sequential decode paths, both of which are measured empirically.

## Introduction

Modern large language models require processing extended contexts spanning hundreds of thousands of tokens. However, the $O(N)$ memory footprint of the Key-Value (KV) cache in standard Softmax attention renders long-horizon generation prohibitively memory-bound. While linear RNNs and state-space architectures achieve constant context memory, they exhibit catastrophic forgetting when retrieving specific key-value pairs across extended horizons.

## Mathematical Formulation

WEFT decomposes attention into a local dense window and a global recurrent state:

y_t = LocalAttention_W(q_t, K_t-W:t, V_t-W:t) + StateReadout(q_t, S_t)

The recurrent associative state evolves according to:

S_t = diag((γ))  S_t-1 + k_t^T x_t

where $γ$ denotes the learned log-decay parameter and $x_t$ is projected into rank-$r$ state space.

## Lean 4 Formal Machine Verification

WEFT's recurrence invariant and factorisation identity are formalised and kernel-checked in Lean 4 with Mathlib, using only the standard axioms (propext, Classical.choice, Quot.sound); no sorry or project-specific axiom remains.

**Theorem 1 (Discrete Scaled-Integer Recurrence Invariant):** For natural-number decay and input terms with γ_num < γ_den, state bound L, and M_in·γ_den ≤ L(γ_den − γ_num), every step satisfies γ_num·S + M_in·γ_den ≤ L·γ_den (`recurrent_lyapunov_stability_invariant`); a generic induction lemma (`recurrent_state_inductive_boundedness`) lifts step invariance to all t ∈ ℕ.

**Theorem 2 (Factorised Matvec Regrouping):** Over ℝ, Σ_k U_ik(Σ_j V_jk x_j) = Σ_j (Σ_k U_ik V_jk) x_j (`low_rank_matvec_associative_real`), so the low-rank state update may be regrouped without changing the result.

**Scope.** Both results are exact over ℕ and ℝ. They do **not** formally prove a continuous real-valued or IEEE-754 geometric-series limit on ‖S_t‖_F, and they do not prove bitwise numerical equality between the block-parallel chunk scan and the sequential decode path. Both are properties of floating-point execution and are reported as measured behaviour rather than as proved theorems.

## Empirical Evaluation

We specify an MQAR protocol across $16k$ to $128k$ horizons for comparing WEFT against matched linear-recurrent baselines. That comparison has not been run at the stated scale, so no MQAR accuracy figure is claimed here. The associative-recall harness in the repository reports 2.0--2.5% for both arms on a short synthetic configuration, which is near chance and supports no claim in either direction.

## Conclusion

WEFT provides a mathematically rigorous foundation for constant-memory sequence modeling.
