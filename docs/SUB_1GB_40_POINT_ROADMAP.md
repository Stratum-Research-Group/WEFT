# 40-Point Roadmap: Frontier Models Below 1 GB (Grounded in `Weft`, `IMF`, and `0.Leanmathlibs`)

## Phase 1: Embedding & Output-Head Compression (Breaking the 5.5 GB Table Floor)
1. ~~**Separate Tied `lm_head` from Input Embeddings**: Decouple `embed_tokens` (`lm_head`) from `embed_tokens_per_layer` so the 262K-way output head stays high-precision while per-layer tables are aggressively compressed.~~
2. ~~**Residual Vector Quantization (RVQ) for Per-Layer Embeddings**: Replace single-stage PQ on `embed_tokens_per_layer` with 2-stage RVQ (`subdim=32`, 256 centroids) to cut `4.7 GB -> ~80 MB` with <0.5% cosine loss.~~
3. ~~**Frequency-Weighted Embedding Precision (Zipf Allocation)**: Guided by `Weft/formal/ZipfTheorems.lean`, keep the top 4,096 most frequent tokens in `int8`/`fp16` and compress the long tail (258K+ tokens) with RVQ.~~
4. ~~**Low-Rank + Sparse Residual Output Head (`lm_head`)**: Factor `lm_head` (`[V, d]`) into a shared `int8` low-rank core plus sparse top-k outlier rows instead of uniform `int4`.~~
5. ~~**On-the-Fly Dequantized Gather (`_embed_tokens`)**: Keep compressed embedding codes in CPU/GPU RAM and gather+dequantize only the active token rows per step (`O(B * seq_len)`).~~
6. ~~**Sub-Byte Codebook Packing for `int4`/PQ Indices**: Pack 4-bit/6-bit codebook indices into `uint32` words with zero padding overhead.~~
7. ~~**Shared Cross-Layer Embedding Projection**: Compress `per_layer_model_projection` (`[8960, 1536]`) jointly with `embed_tokens_per_layer` using a single shared basis.~~
8. ~~**Vocabulary-Aware Calibration**: Sample calibration tokens proportional to Zipf frequency so rare-token embeddings don't distort `lm_head` quantization scales.~~

## Phase 2: Non-Euclidean Lattice & Geometry (`E8`, `Leech24`, `0.Leanmathlibs/lattices`)
9. ~~**24-Dimensional Leech Lattice ($\Lambda_{24}$) Default**: Standardize on `leech24_ldlq` (`Weft/formal/LeechLatticeGolayInvariants.lean`) over `e8_ldlq`—already proven to hit **80% top-1** at **38% smaller size**.~~
10. ~~**1-BPW Leech-24 Golay Codebook**: Implement a 1.0-BPW Golay-24 codebook mode (analogous to `e8_1bpw_ldlq`) to capture $\Lambda_{24}$'s denser sphere packing below 1.5 BPW.~~
11. ~~**Hadamard-Givens Incoherence Pre-Rotation**: Use `Weft/formal/HadamardIncoherenceInvariants.lean` (`block_dim=32` FWHT + Rademacher signs) on all linear layers before lattice assignment.~~
12. ~~**Fisher/Hessian-Metric LDLQ Error Propagation**: Propagate block quantization residuals in the $H^{-1}$ metric (`H = E[x x^T]`) rather than Euclidean MSE.~~
13. ~~**Cross-Layer Shared Orthogonal Frames**: Share `signs_in` and `smooth_scales` metadata across layers of identical width to trim container overhead.~~
14. ~~**4-Bit Superblock Scales (`u4_scales`)**: Store per-block scales as packed 4-bit nibbles + `fp16` group `super_scale` (`8` blocks/group).~~
15. ~~**Lattice Coset Consistency Checks**: Leverage `0.Leanmathlibs/formal-math/lattices/ConsistencyDefs.lean` to verify lattice coset decoding invariants at conversion time.~~

## Phase 3: Breaking the `WeftSubBitLinear` Rank-64 Bottleneck
16. ~~**Block-Diagonal / Multi-Head `WeftSubBitLinear`**: Partition `(out, in)` into `G` independent blocks instead of a single global `rank=64` bottleneck (`Weft/formal/LittleBitTheorems.lean`).~~
17. ~~**Cross-Layer Tensor-Train / Shared-Basis Factorization**: Factor `(L, out, in)` across all `L` transformer layers into a shared `U`/`V` dictionary + tiny per-layer `l_scale` vectors.~~
18. ~~**Spectral-Decay Adaptive Bit Allocation**: Use `Weft/formal/SpectralDecayTheorems.lean` (`gamma`) to assign `e8_1bpw_ldlq` to high-decay layers and `leech24_ldlq` to flat-spectrum layers.~~
19. ~~**Attention vs. MLP Mixed Precision (`hybrid_1bpw_e8` / `hybrid_1bpw_leech24`)**: Keep `q_proj`, `k_proj`, `v_proj`, `o_proj`, and `down_proj` at `leech24_ldlq` while compressing `gate_proj`/`up_proj` to `1 BPW`.~~
20. ~~**MoE Expert Pruning & Shared-Expert Folding**: For MoE models (`Qwen4-35B-A3B`, `Weft/formal/MoERoutingInvariants.lean`, `PreGatedMoERoutingInvariants.lean`), quantize cold experts to `1 BPW` and hot/shared experts to `leech24_ldlq`.~~

## Phase 4: Proof-Guided Block-Wise Distillation (Fitting 16 GB VRAM)
21. ~~**Layer-by-Layer Block-Wise KL Distillation**: Instead of full-model 35-layer autograd (which OOMs 16 GB VRAM), distill **one transformer block at a time** against cached FP16 block outputs.~~
22. ~~**Streaming CPU-Offloaded Optimizer States**: Keep AdamW `exp_avg`/`exp_avg_sq` on 64 GB DDR5 while running forward/backward of a single block on 16 GB CUDA.~~
23. ~~**Top-K Sparse Logit KL Loss**: Distill only the top-128 teacher logits per token instead of all `262,144` vocab logits, cutting `lm_head` backward memory by **2000x**.~~
24. ~~**Straight-Through Estimator (STE) for Bitboards**: Allow `WeftSubBitLinear` bitboards (`u_packed`, `v_packed`) to flip during block-wise distillation.~~
25. ~~**Standalone Proof-Guided Cut Selection**: Use WEFT's own Hessian/spectral sensitivity bounds to identify minimal-error layer cut points for block-wise distillation.~~
26. ~~**Scale-Invariant AdamW Calibration**: Keep RMS-normalized per-parameter learning rates (`weft/calibration.py`) so small-norm layers (`per_layer_input_gate`) never overshoot.~~

## Phase 5: Formal Verification & Zero-Leakage Gates
27. ~~**Extend `certify_intervals` to `e8_ldlq` & `leech24_ldlq`**: Emit per-layer Frobenius and spectral-norm error bounds (`Weft/formal/OrthonormalityBounds.lean`) into `.weft` metadata.~~
28. ~~**Zero-Leakage Reload Gate (`reload_weft_into_hf_model`)**: Always zero all non-skipped parameters and persistent buffers before reloading `.weft` with CRC32 verification.~~
29. ~~**Held-Out Perplexity Gate (`audit_weft_certainty.py`)**: Require `weft_ppl / fp16_ppl <= 1.20` on `40+` unseen FineWeb-Edu sequences.~~
30. ~~**Chat-Template Parity Gate**: Verify C++ (`weft_chat_template.h`) and Python (`weft/chat_template.py`) match HF `apply_chat_template` across `gemma4`, `qwen25`, `llama3`, `mistral3`, `phi3`.~~
31. ~~**Automated Escalation Pipeline (`rebuild_and_verify_fleet.py`)**: Auto-escalate `num_shells` or fallback from `1 BPW` to `leech24_ldlq` when a model fails `cos_sim >= 0.90` or `kl_div <= 1.0`.~~
32. ~~**Asymptotic BPW Accounting**: Track exact bits-per-weight (`Weft/formal/AsymptoticBPW.lean`) including scales, signs, and codebook headers in every report.~~

## Phase 6: Runtime, Streaming & Container Efficiency
33. ~~**Fused Triton `leech24` + `e8_1bpw` 2-Shell GEMV**: Keep `B=1` decode in a single fused Triton kernel (`weft/e8_polytope.py`, `weft/leech_polytope.py`) with zero intermediate materialization.~~
34. ~~**Fused `RMSNorm` + `SwiGLU` + `RoPE` Kernels**: Minimize VRAM bandwidth bottlenecks during `CUDAGraph` decode (`weft/serve_any.py`).~~
35. ~~**Paged & Quantized KV Cache**: Implement `Weft/formal/PagedKVCacheQuantization.lean` (`int4`/`fp8` KV cache) for long-context serving under 16 GB VRAM.~~
36. ~~**Direct Mmap Loading (`verify_checksum=False` Fast Path)**: Memory-map `.weft` containers directly from `/run/media/akarta/AI/weft/` without duplicating into RAM.~~
37. ~~**Zstd / Entropy-Coded Payload Blocks**: Replace `zlib` with `zstd` for faster decompression and smaller `.weft` container sizes.~~
38. ~~**Single-Binary C++ Server (`weft_server.cpp`)**: Serve verified `.weft` models with OpenAI-compatible `/v1/chat/completions` and SSE streaming.~~
39. ~~**Multi-Model Fleet Manifest**: Maintain a versioned manifest of Nov 2026+ models with target BPW, cosine similarity, held-out PPL, and `.weft` SHA256.~~
40. **End-to-End `< 1 GB` Target Benchmark**: Validate the full stack (RVQ/Zipf embeddings + block-wise top-K KL distillation + 1-BPW Leech-24/E8) on `google/gemma-4-E2B-it` and `Qwen/Qwen4-35B-A3B` until `< 1 GB` passes `cos_sim >= 0.95`, `top1 >= 80%`, and `ppl_ratio <= 1.20`.
