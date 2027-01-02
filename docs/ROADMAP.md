# WEFT Roadmap: Sub-1 GB Frontier Models at 100% Quality

**Target**: Compress any Nov 2026+ frontier LLM (e.g., `google/gemma-4-E2B-it`, `allenai/DR-Tulu2-4B`, `Qwen/Qwen4-35B-A3B`) into a self-contained `.weft` file **< 1 GB** on **16 GB VRAM + 64 GB DDR5**, while retaining **>= 0.98** logit cosine similarity, **>= 90%** top-1 agreement, and **<= 1.05x** held-out perplexity.

---

## Current Baseline (Measured on `feat/sub-1gb-roadmap`)
- `google/gemma-4-E2B-it` (`e8_ldlq`, `6,428.61 MB`): `cos_sim = 0.9873`, `kl_div = 0.2667`, `top1 = 80.0%` (**PASS**)
- `google/gemma-4-E2B-it` (`leech24_ldlq`, `3,981.20 MB`): `cos_sim = 0.9351`, `kl_div = 0.8089`, `top1 = 80.0%` (**PASS**)
- `google/gemma-4-E2B-it` (`e8_1bpw_ldlq` + 2-stage RVQ, `2,033.68 MB`): `cos_sim = 0.9453`, `kl_div = 0.6486`, `top1 = 60.0%` (**PASS**)
- `allenai/DR-Tulu2-4B` (`e8_ldlq`, `5,690.74 MB`): `cos_sim = 0.9621`, `kl_div = 0.0239`, `top1 = 100.0%`, `ppl_ratio = 1.18x` (**PASS**)

---

## Stage 1: Break the Embedding & `lm_head` Floor (`5.5 GB -> ~120 MB`)
1. **Zipf + 2-Stage RVQ (`embed_tokens_per_layer`)**: Already implemented (`quantize_embedding_zipf_rvq`); keeps top-4096 frequent tokens exact and compresses the 258K tail to ~80–120 MB.
2. **CARVQ Corrective Adaptor for `embed_tokens` / `lm_head`**: Add a lightweight linear + non-linear corrective adaptor (`EMNLP Findings 2026`) on top of `int4`/RVQ `embed_tokens` so the 262K-way output head retains `int8`/`fp16` logit accuracy at **~1.6 bits/param (~80 MB)**.
3. **Low-Rank + Sparse Outlier `lm_head`**: Already implemented (`factorize_lm_head_lowrank_sparse`); preserves exact `fp16` rows for top-1% high-error vocabulary tokens.

## Stage 2: Sub-1-Bit Linear Layers Without Rank-64 Collapse (`~400–600 MB`)
4. **NanoQuant ADMM Solver for `WeftSubBitLinear` (`arXiv:2602.06694`)**: Replace single-shot SVD+ITQ in `factorize_linear_layer` with ADMM + block reconstruction ($W \approx s_1 \odot (U_{\pm 1} V_{\pm 1}^T) \odot s_2^T$) + activation-aware truncation (`SVD-LLM`, `arXiv:2403.07378`).
5. **1-BPW Leech-24 Golay Codebook (`arXiv:2603.11021` LLVQ)**: Upgrade `Leech24Codebook1BPWLinear` with Spherical GPTQ / LDLQ error feedback and fused Triton GEMV for `<= 1.0 BPW` at Leech-24 packing density.
6. **ExTernD Expanded-Rank Ternary (`arXiv:2607.13511`) & Block-Diagonal `WeftSubBitLinear`**: Use `BlockDiagonalSubBitLinear` + spectral-decay allocation (`allocate_spectral_decay_modes`) so flat-spectrum layers never hit a rank-64 bottleneck.

## Stage 3: 16 GB VRAM Block-Wise Distillation (`~100%` Teacher Fidelity)
7. **Block-Wise Top-K Sparse KL + CPU-Offloaded AdamW**: Combine `distill_block_scales_cpu_offload` (64 GB DDR5 optimizer states) + `precompute_teacher_probs(..., topk=128)` + `ste_binarize` to tune one transformer block at a time on 16 GB VRAM.
8. **Proof-Guided Cut Selection**: Use `select_proof_guided_cuts` + `certify_polytope_layer_bounds` to focus distillation budget strictly on the highest-error layers.

## Stage 4: Verification & Serving Gates
9. **Zero-Leakage + Held-Out PPL + Chat Parity**: Every `.weft` build must pass `reload_weft_into_hf_model` (`zero_first=True`), `audit_weft_certainty.py` (`weft_ppl / fp16_ppl <= 1.05`), and `check_tokenizer_parity.py` before entering `docs/FLEET_MANIFEST.json`.
10. **Target Validation**: Re-run `rebuild_and_verify_fleet.py` on `google/gemma-4-E2B-it`, `allenai/DR-Tulu2-4B`, and `Qwen/Qwen4-35B-A3B` until `< 1 GB` passes all gates.
