# Volume XLV, Chapter 2: `inference_mode()`, `512x512` `RowPool` Parity, and `4L-1024` Benchmarks

## 1. Runtime & Evaluation Polish
- `weft/incoherence_rotation.py`: `_try_triton_incoherence` avoids redundant `.to(device, float32).contiguous()` allocations when `signs_in` and `smooth_scales` are already on-device and contiguous.
- `weft/serve_any.py`: `generate` and `generate_step` are decorated with `@torch.inference_mode()`.
- `scripts/eval_hf_subbit_quality.py`: Added `leech24_ldlq` evaluation preset.
- `tests/test_cpp_e8_model_forward.py`: Added `test_cpp_rowpool_multithreaded_512_exact` verifying `RowPool` multi-threaded parity across `e8_ldlq` and `e8_1bpw_ldlq` (`u4_scales=True`).

## 2. `4L-1024` (`e8_ldlq`, `pack_int4=True`, `u4_scales=True`) Measurements
- **Python CUDA `generate()`:** `68.21 tok/s`
- **C++ `e8_polytope_packed4_forward` + `RowPool`:** `0.084s` load, **`530.63 tok/s`** decode
