# Sensitivity-Bounded Shell Allocation, CUDA Chunking, and Vocabulary Compression

**Author:** Stratum Research Group (WEFT Architecture)  
**Codebase Artifacts:** [`weft/converter.py`](../../weft/converter.py), [`weft/calibration.py`](../../weft/calibration.py), [`weft/cli.py`](../../weft/cli.py), [`weft/sensitivity_allocator.py`](../../weft/sensitivity_allocator.py)

---

## Abstract
Uniform multi-shell quantization wastes bits on insensitive MLP projections while under-allocating attention `k_proj`/`v_proj` and `lm_head`, and can even exceed FP16 (`16.0 BPW`) when 3-shell $E_8$ (`18.0 BPW`) is applied to large vocabularies. We document WEFT's **sub-FP16 sensitivity shell cap**, **tied `embed_tokens`/`lm_head` deduplication**, **16,384-row CUDA chunking** for `>50k`-row `lm_head` projections, **scale-anchor L2 regularization** in `refit_polytope_scales_adamw`, and **row-wise `int4`/`int8` embedding compression**.

---

## 1. Sub-FP16 Shell Cap & Tied-Weight Deduplication
- **Sub-FP16 cap:** When `sensitivity_allocate=True`, `convert_model_to_weft` promotes `lm_head`, `.k_proj`, `.v_proj`, and layer 0 (`layers.0.` / `h.0.`) up to `min(max_sub_fp16, num_shells + 1)`, where `max_sub_fp16 = int(15.5 // bpw_per_shell)` (`2` for packed $E_8$, `3` for `leech24`).
- **Tied `lm_head` deduplication:** Even when `quantize_lm_head=True`, if `lm_head.weight` equals an already-stored embedding tensor in `container.dense`, `converter.py` records it in `tied_tensors` instead of storing a duplicate quantized matrix.

---

## 2. Scale-Anchor L2 Regularization & Bias-Aware Calibration
Two subtle failure modes discovered during `DeepSeek-R1-Distill-Qwen-1.5B` and `gpt2` end-to-end testing were resolved in `weft/calibration.py`:
1. **Nested bias lookup:** `IncoherentE8Linear`, `IncoherentLeech24Linear`, and `IncoherentE8_1BPWLinear` store bias on `base_e8.bias` / `base_l24.bias` / `base_1bpw.bias`. On Qwen2/DeepSeek-R1 `k_proj` (bias in `[-398, +402]`), omitting `bias` from `y_ref` caused AdamW to inflate scales to `2.880x`.
2. **Nullspace L2 anchor:** When `N_samples < in_features` (e.g., 128 tokens on GPT-2 `mlp.c_proj` with `in_features=3072`), unconstrained AdamW overfit the nullspace (`4.832x` norm blowup). Adding `(anchor_reg * y_scale) * sum((p - p0)^2.mean())` stabilizes scale refit across arbitrary calibration sizes (`test_refit_polytope_scales_adamw_preserves_norm_with_large_bias`).

---

## 3. CUDA Row-Chunking & CLI Integration
For matrices with `rows > 50000` (e.g., `151936 × 1536` `lm_head`) under `quant_device="auto"`, `converter.py` quantizes 16,384-row slices on CUDA and concatenates them on CPU, avoiding 16 GB VRAM OOMs while keeping conversion fast. All flags (`--quant-mode`, `--num-shells`, `--pack-int4`, `--u8-scales`, `--quantize-embeddings`, `--quantize-embeddings-int4`, `--sensitivity-allocate`, `--quant-device`, `--use-smoothquant`, `--compress-entropy`, `--packed-runtime`) are exposed in `weft/cli.py`.
