# Volume XLIV, Chapter 2: `DeepSeek-R1-1.5B` Sensitivity Allocation and Load Profiling

## 1. Load Breakdown (`1109.00 MB`, `5.01 BPW`)
Profiling `UniversalSubBitModel([OUT_WEFT], packed_runtime=True).to("cuda")` on `DeepSeek-R1-1.5B` showed:
- `WeftModelContainer.load`: `19.41s`
- Total CPU model construction (`UniversalSubBitModel`): `23.28s` (`3.87s` module assembly)
- Host-to-Device (`.to("cuda")`): **`0.90s`**

## 2. Sensitivity-Allocated `e8_ldlq` (`u4_scales=True`)
Enabling `sensitivity_allocate=True` on `DeepSeek-R1-1.5B` (`5.01 BPW`, `1109.00 MB`) improved `avg_cos` from `0.8846` (`1/3` top-1) to **`0.8951`** (`2/3` top-1) and `gen = 0.93 tok/s` on CUDA (`1.21 tok/s` in C++). Also fixed `_load_extra_shell_scales` in `weft/format.py` so multi-shell `u4_scales` containers load cleanly in both `packed_runtime=True` and `False`.
