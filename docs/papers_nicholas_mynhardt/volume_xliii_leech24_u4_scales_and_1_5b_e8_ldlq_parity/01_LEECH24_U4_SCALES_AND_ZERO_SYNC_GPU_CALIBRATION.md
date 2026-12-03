# Volume XLIII, Chapter 1: Leech-24 `u4_scales`, Row-Tiled GEMV, and Zero-Sync GPU Calibration

## 1. Completing `u4_scales` Across Leech-24 ($\Lambda_{24}$)
With `u4_scales=True`, `Leech24PolytopeLinear` packs two 4-bit `[0..15]` block-scale indices per `uint8` byte (`bs_cols = ceil(num_blocks / 2)`), wired through:
- `_l24_packed_u8_gemv_rowtiled_kernel` (`BLOCK_M=16, BLOCK_BLK=4, IS_U4`) and `_l24_packed_u8_kernel` (`IS_U4`) in `weft/leech_polytope.py`,
- `add_leech24_linear` / `add_incoherent_leech24_linear` in `weft/format.py` and `weft/converter.py`,
- `load_bs24` and `E8Linear::gemv` (`sh.is_leech24`) in `csrc/cli/weft_container.h`.

## 2. Eliminating GPU$\to$CPU Sync & Non-Writable Buffer Warnings
- Moving `capture_model_calib_inputs` hook accumulation to stay on-device until the final `torch.cat(...).cpu().float()` cut 196-layer `DeepSeek-R1-1.5B` calibration from `386.46s` (CPU) / `107.06s` (per-hook sync) to **`10.34s`**.
- Wrapping `zlib.decompress` outputs in `bytearray` in `WeftModelContainer.load` eliminated PyTorch's read-only NumPy buffer warnings.
