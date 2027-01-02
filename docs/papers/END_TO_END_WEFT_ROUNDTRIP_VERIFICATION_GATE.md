# Paper #31: End-to-End `.weft` Pre- vs Post-Quantization Verification Gate & External HF Cache

**Volume LV — Stratum WEFT Engineering Monograph**  
**Date:** 2026-12-04

---

## Abstract

To ensure serialized `.weft` containers faithfully preserve the underlying HuggingFace LLM before rebuilding the model fleet, we implemented:

1. **External HF Cache Migration (`/run/media/akarta/AI/cache/huggingface`)**: Symlinked `~/.cache/huggingface -> /run/media/akarta/AI/cache/huggingface` (`686G` free on `/dev/sde1`), keeping `/` free (`313G` available).
2. **End-to-End `.weft` Roundtrip Gate (`scripts/eval_hf_subbit_quality.py`)**: Added `evaluate_weft_roundtrip(...)` and `--weft-roundtrip`, which:
   - Evaluates the original HF FP16/BF16 model on prompts (`logits`, `top-1`/`top-5`, `PPL`, greedy `generate()`).
   - Converts `state_dict` + `config` to a `.weft` container via `convert_model_to_weft` (with captured calibration inputs for LDLQ).
   - Reloads the `.weft` file with `UniversalSubBitModel(..., packed_runtime=True, verify_checksum=True)` and compares pre- vs post-`.weft` logit cosine similarity, KL divergence, top-1/top-5 agreement, PPL, and side-by-side generated text.
   - Enforces configurable pass/fail thresholds (`--min-cos-sim`, `--max-kl-div`) and exits non-zero on gate failure.
3. **Offline Regression Test (`tests/test_triton_cuda_kernels.py`)**: Added `test_weft_roundtrip_pre_vs_post_gate` verifying the full `HF -> convert_model_to_weft -> UniversalSubBitModel` roundtrip on CUDA (`15 passed in 9.03s`).
