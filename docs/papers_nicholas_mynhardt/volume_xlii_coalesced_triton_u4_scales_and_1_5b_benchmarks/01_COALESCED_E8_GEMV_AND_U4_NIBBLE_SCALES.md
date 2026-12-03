# Volume XLII, Chapter 1: Coalesced Row-Tiled E8 1-BPW GEMV and 4-Bit Nibble Block Scales

## 1. Row-Tiled Triton GEMV (`BLOCK_M=32, BLOCK_BLK=8`)
In `weft/e8_polytope.py`, `_try_triton_e8_1bpw_gemv` dispatches `batch == 1` decode to `_e8_1bpw_gemv_rowtiled_kernel`:
- Each CTA computes `32` output rows simultaneously across `8` E8 blocks (`64` input coordinates) per loop step.
- `x * scale_g` (`[8, 8]`) is loaded once per CTA and reused across all `32` rows, while `super_scale` (`[32]`) is loaded once per 8-block superblock.
- On `8960 x 1536` (`num_shells=2`, RTX 5060 Ti), latency drops from `3.507 ms/call` to `2.731 ms/call` (`22.1%` faster).

## 2. 4-Bit Nibble Scale Compression (`bs_u4`)
`quantize_block_scales_u4` / `dequantize_block_scales_u4` pack two 4-bit `[0..15]` scale indices per `uint8` byte (`bs_cols = ceil(num_blocks / 2)`), wired end-to-end through:
- `E8Codebook1BPWLinear(u4_scales=True)` and `IS_U4: tl.constexpr` in Triton,
- `WeftModelContainer` `.weft` metadata (`"u4_scales": true`) and `weft convert --u4-scales`,
- `csrc/cli/weft_container.h` (`rd_1bpw_shell` nibble extraction).

On `DeepSeek-R1-Distill-Qwen-1.5B` (2 shells), `u4_scales=True` reduces `.weft` size from `1216.65 MB` (`4.52 BPW`, `3.54x`) to `1067.16 MB` (`3.52 BPW`, `4.54x`).
