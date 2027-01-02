# Packed Runtime Execution, Zlib Containers, and Native C++ Inference Parity

**Author:** Stratum Research Group (WEFT Architecture)  
**Codebase Artifacts:** [`weft/format.py`](../../weft/format.py), [`weft/serve_any.py`](../../weft/serve_any.py), [`csrc/cli/weft_container.h`](../../csrc/cli/weft_container.h), [`csrc/cli/weft_model_loader.h`](../../csrc/cli/weft_model_loader.h), [`csrc/cli/weft_layer_forward.h`](../../csrc/cli/weft_layer_forward.h), [`csrc/avx512/e8_1bpw_avx512.h`](../../csrc/avx512/e8_1bpw_avx512.h)

---

## Abstract
Unpacking 4-bit `.weft` containers into `float32` buffers at load time inflates runtime VRAM by up to $8\times$ (causing a `2.66 GB` 2-shell `DeepSeek-R1-Distill-Qwen-1.5B` model to exceed `12.6 GiB` and OOM a 16 GB GPU). We implement end-to-end **packed runtime execution** (`packed_runtime=True`) in both Python (`UniversalSubBitModel`) and native C++ (`weft_container.h`, `weft_model_loader.h`, `weft_layer_forward.h`), alongside `zlib` payload compression (`compress_entropy=True`), `int4`/`int8` row-quantized embeddings with on-the-fly row gather (`embed_at`), and full C++ support for `e8_1bpw`, `e8_incoherent`, `e8_1bpw_incoherent`, `leech24_polytope`, and `leech24_incoherent`.

---

## 1. Python Packed Runtime & On-the-Fly Embedding Gather
- **`float16` lattice buffers:** Default `E8PolytopeLinear` and `Leech24PolytopeLinear` buffers use `torch.float16` (exact for $\{-1, -0.5, 0, 0.5, 1\}$), cutting unpacked `DeepSeek-R1-1.5B` VRAM from `12.6+ GiB` to `7.064 GiB`.
- **`packed_runtime=True`:** `WeftModelContainer.get_e8_linear(..., packed_runtime=True)` retains `packed_e8_points` (`uint8`), `bs_u8` (`uint8`), and `super_scale` (`float16`), dropping `DeepSeek-R1-1.5B` (197 layers including 3-shell `lm_head`) to **`3.641 GiB`** VRAM.
- **Packed embeddings:** `WeftModelContainer.load(..., keep_packed_embeddings=True)` preserves `int4` (`uint8` + `.__i4scale__` + `.__i4shape__`) and `int8` (`int8` + `.__i8scale__`) embeddings; `UniversalSubBitModel.forward` dequantizes only queried `input_ids` rows.

---

## 2. Native C++ Container & Forward Parity
- **Zero-link-flag `zlib` decompression:** `csrc/cli/weft_container.h` loads `uncompress` from `libz.so.1` via `dlopen` (`rd_bytes`), supporting compressed `dense`, `subbit`, `e8_*`, and `leech24_*` payloads without requiring `-lz`.
- **Incoherent Hadamard & Leech-24 in C++:** `E8Linear::gemv` applies `smooth_scales`, `signs_in`, and orthonormal block FWHT when `block_dim > 0`; `leech24_*` blocks expand $24\text{D}$ scales into $3 \times 8\text{D}$ sub-blocks to reuse AVX-512 `e8_polytope_linear_forward`, while `csrc/avx512/e8_1bpw_avx512.h` provides native AVX2/AVX-512 GEMV for Python CPU `E8Codebook1BPWLinear`.
- **Packed C++ `embed_at`:** `weft_model_loader.h` and `weft_layer_forward.h` store `embed_i4` / `embed_i8` + `embed_scales` directly in `Model`, decoding rows on demand.

---

## 3. Verification
All 3 end-to-end C++ vs Python transformer parity tests in `tests/test_cpp_e8_model_forward.py` pass to within `atol=2e-2` across `e8`, `e8_1bpw`, `e8_1bpw_ldlq`, `subbit`, and `leech24_incoherent` with `compress_entropy=True`, `u8_scales=True`, and `quantize_embeddings_int4=True`.
