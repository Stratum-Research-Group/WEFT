# Volume LV: End-to-End `.weft` Pre- vs Post-Quantization Verification Gate

**Paper #31:** [END_TO_END_WEFT_ROUNDTRIP_VERIFICATION_GATE.md](../../papers/END_TO_END_WEFT_ROUNDTRIP_VERIFICATION_GATE.md)

## Scope
- `~/.cache/huggingface -> /run/media/akarta/AI/cache/huggingface` (`686G` free on `/dev/sde1`).
- `evaluate_weft_roundtrip` & `--weft-roundtrip` CLI gate in `scripts/eval_hf_subbit_quality.py`.
- `test_weft_roundtrip_pre_vs_post_gate` in `tests/test_triton_cuda_kernels.py` (`15 passed`).
