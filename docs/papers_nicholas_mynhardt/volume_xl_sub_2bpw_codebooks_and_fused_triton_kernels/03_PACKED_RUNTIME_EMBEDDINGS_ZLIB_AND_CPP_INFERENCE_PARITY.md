# Volume XL: Sub-2-BPW Lattice Codebooks, Fused Triton Kernels, and Native C++ Parity
## Chapter 3: Packed Runtime Embeddings, Zlib Containers, and Native C++ Inference Parity

**Author:** Nicholas Charles Mynhardt  
**Status:** Working draft — implemented in `weft/format.py`, `weft/serve_any.py`, `csrc/cli/weft_container.h`, `csrc/cli/weft_model_loader.h`, `csrc/cli/weft_layer_forward.h`, and `csrc/avx512/e8_1bpw_avx512.h`  

### Epistemological Trajectory
- **Stage 1 (Empirical Paradox):** Even with 2-shell quantized linear layers, expanding `float32` `e8_points` and `float16` `embed_tokens` (`151936 × 1536`) in RAM/VRAM inflates runtime memory by $4\text{--}8\times$, while native C++ inference previously lacked `zlib` decompression, incoherent Hadamard transforms, `e8_1bpw`, `leech24`, and packed `int4`/`int8` embeddings.
- **Stage 2 (Physical Mechanism):** `packed_runtime=True` + `keep_packed_embeddings=True` retain `uint8` nibbles, `uint8` superblock scales, and `int4`/`int8` embedding rows in both Python (`UniversalSubBitModel`) and C++ (`Model::embed_at`), while `csrc/cli/weft_container.h` dynamically resolves `uncompress` from `libz.so.1` via `dlopen` (`rd_bytes`) with zero extra link flags.
- **Stage 3 (Verified Artifact):** `tests/test_cpp_e8_model_forward.py` confirms exact C++ vs Python transformer logit parity across `e8`, `e8_1bpw`, `e8_1bpw_ldlq`, `subbit`, and `leech24_incoherent` with `compress_entropy=True`, `u8_scales=True`, and `quantize_embeddings_int4=True` (`3 passed`).

### Lean Certification Anchor
Bitboard container and interval certification invariants are machine-checked in [`formal/BitboardOccupancyInvariants.lean`](../../../formal/BitboardOccupancyInvariants.lean) and [`formal/WeightSpaceProgrammingInvariants.lean`](../../../formal/WeightSpaceProgrammingInvariants.lean).
