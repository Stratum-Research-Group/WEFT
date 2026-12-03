# Volume XLVI, Chapter 1: 3D Triton Transformer Dispatch (`x.ndim >= 2`) and `mmap` Slicing

## 1. Diagnosing the `reconstruct_weight()` Fallback with `cProfile`
`cProfile` on `4L-1024` `UniversalSubBitModel.generate()` showed `reconstruct_weight()` (`_unpack_int4_nibbles_torch` + `dequantize_block_scales_u4`) executing on every layer because `E8PolytopeLinear.forward`, `E8Codebook1BPWLinear.forward`, and `Leech24PolytopeLinear.forward` checked `x.ndim == 2` while transformer hidden states are 3D `(batch, seq_len, hidden)`. Accepting `x.ndim >= 2` with `x.reshape(-1, x.shape[-1])` jumped `4L-1024` CUDA `generate()` from `68.21 tok/s` to **`264.32 tok/s`**.

## 2. Clean `mmap` Slicing (`verify_checksum=False`)
In `weft/format.py`, `WeftModelContainer.load` indexes `mm[base_off + off : base_off + off + ln]` directly on `mmap.mmap` rather than `memoryview(mm)[payload_start:]`, avoiding `BufferError: cannot close exported pointers exist` on uncompressed payloads. Exposed via `--no-verify-checksum` in `weft/cli.py`.
