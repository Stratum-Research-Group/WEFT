# Volume XLI, Chapter 1: Packed Leech-24 Scales in C++ and SmoothQuant-Fused Triton FWHT

## 1. Eliminating Eager Scale Expansion in `weft_container.h`
During `.weft` ingestion in `csrc/cli/weft_container.h`, `E8Shell` now retains `bs_u8` (`std::vector<uint8_t>`) and `super_scale` (`std::vector<float>`) without eager expansion:
- `load_bs` handles `e8_polytope` and `e8_incoherent` (`bs_u8.size() == out * num_blocks`).
- `load_bs24` handles `leech24_polytope` and `leech24_incoherent` (`bs_u8.size() == out * (num_blocks / 3)`), avoiding the $3\times$ float replication (`12\text{ B} \to 1\text{ B}` per 24-weight block) until `E8Linear::gemv` decodes the active layer into a `thread_local` buffer.

## 2. Fusing SmoothQuant Scaling into `_fwht_signs_kernel`
In `weft/incoherence_rotation.py`, `_try_triton_incoherence` accepts an optional `smooth_scales` vector and dispatches `_fwht_signs_kernel` with `HAS_SQ: tl.constexpr`:
1. Load activation tile `xv` (`BLOCK_D <= 32`).
2. If `HAS_SQ`, divide by `sqv` in-register (`xv = xv / sqv`).
3. Multiply by Rademacher signs `sv` and apply orthonormal $H_B$ via `tl.sum(hmat * xs[None, :], axis=1)`.

All three incoherent wrappers (`IncoherentE8Linear`, `IncoherentE8_1BPWLinear`, `IncoherentLeech24Linear`) pass `smooth_scales=self.smooth_scales` directly into `apply_incoherence_transform`.
