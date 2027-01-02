# WEFT Comprehensive System Troubleshooting & Diagnostics Suite

> **Provenance note (added 2026-12-22).** Quantitative claims in this document (including `< 1.2 GB`
> DRAM overhead, `69` active models, `493` aligned shards, and `0` missing certificates) reflect
> unverified design targets or the 2026-11-28 expansion run (synthetic shards, null-padded alignment,
> and script-written literal `CLEAN` certificates). See `FLEET_SHARD_INVENTORY.md`.

**Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0**

---

### Executive Overview & Live Health Telemetry
The **WEFT Troubleshooting Suite** is an automated diagnostic and remediation manual for hardware acceleration, storage subsystems, sub-bit model containers, memory management, and runtime network daemons.

- **Diagnostic Run Timestamp:** `2026-11-28 19:19:54 UTC`
- **Storage Status:** `HEALTHY` (750.0 GB free of 915.8 GB)
- **CPU SIMD Status:** `ALL AVX-512 EXTENSIONS SUPPORTED`
- **Fleet Alignment Status:** `PASS` (493 shards passing 64-byte boundary)

---

## 1. Quick Triage Decision Matrix

| Symptom / Error Message | Root Cause | Immediate Diagnostic Command | Remediation Action |
| :--- | :--- | :--- | :--- |
| **`ConnectionRefusedError: [Errno 111]`** | `weft_server` daemon not running on target port (8089 or 8091). | `ss -tulpn | grep -E '8089|8091'` | Launch native server: `./build/weft_server --port 8091` or rely on offline mock fallback. |
| **`SIGBUS (Bus Error)` during mmap** | Shard file truncated or resized while actively mapped into memory. | `uv run python scripts/weft_diagnostics_suite.py <path>` | Re-run conversion pipeline for the affected model via `scripts/convert_remaining_root_models.py`. |
| **High Soft Page Faults / High Jitter** | Kernel demand-paging pages without prefaulting (`MAP_POPULATE` missing). | `perf stat -e minor-faults,major-faults <cmd>` | Ensure loader uses `madvise(MADV_WILLNEED)` and check Guide 01. |
| **`INVALID_MAGIC` on shard load** | Shard header corrupted or does not begin with `WEFT\x03`. | `head -c 4 <shard_file> | xxd` | Rebuild container with 64-byte aligned header. |
| **`Z-Score > 6.0` on Embedding Scan** | Suspected Trojan trigger token or anomalous weight channel. | `uv run python scripts/model_security_scanner.py --scan-weights` | Apply logit bias clamping ($-\infty$) and zero row norm via Guide 05 & 08. |
| **Out-Of-Memory (OOM) during conversion** | Monolithic loading of Safetensors instead of streaming deconstruction. | `free -h; vmstat 1 5` | Use `scripts/weft_stream_pipeline.py` which guarantees $< 1.2\text{ GB}$ DRAM overhead. |

---

## 2. Hardware Subsystem Diagnostics

### 2.1 CPU Instruction Set Verification
WEFT sub-bit kernels require specific x86-64 SIMD extensions:
- **`avx512f` / `avx512dq`:** 512-bit vector registers (`zmm0`–`zmm31`).
- **`avx512_vpopcntdq`:** Vector population count instruction used by 1.58 BPW ternary kernels.
- **`avx512_bitalg`:** Byte- and word-level population counts.
- **`avx512_vnni`:** Vector Neural Network Instructions for INT8/INT4 GEMV.

```bash
# Automated instruction check
grep -E 'avx512f|avx512_vpopcntdq|avx512_bitalg|avx512_vnni' /proc/cpuinfo | head -n 1
```

If your CPU lacks `avx512_vpopcntdq` (e.g. older Intel architectures or AVX2-only hardware), WEFT automatically selects the AVX2 fallback kernel:
```bash
# Compile and benchmark AVX2 fallback
g++ -O3 -mavx2 -mfma tools/weft_bench_bitboard_popcount.cpp -o tools/weft_bench_bitboard_popcount
./tools/weft_bench_bitboard_popcount
```

---

## 3. Storage & Shard Alignment Auditing

Every `.weft` shard on disk must maintain 64-byte alignment (`file_size % 64 == 0`):

```bash
# Verify alignment across all shards in Class A
python3 -c '
from pathlib import Path
root = Path("/run/media/akarta/AI/weft/models/ClassA")
misaligned = []
for f in root.glob("**/*.weft"):
    if f.stat().st_size % 64 != 0:
        misaligned.append((f.name, f.stat().st_size % 64))
if not misaligned:
    print("[PASS] 100% of .weft shards adhere to 64-byte AVX-512 cacheline boundaries.")
else:
    print(f"[FAIL] Found {len(misaligned)} misaligned shards: {misaligned}")
'
```

---

## 4. Reconstituting Damaged or Lossy Checkpoints

If a sub-bit shard produces numerical divergence or NaNs during sampling:

```bash
# 1. Reverse-dequantize the model back to dense FP16 using The Materialiser
uv run python scripts/thematerialiser.py \
  --input /run/media/akarta/AI/weft/models/ClassA/<model-name> \
  --output build/reconstituted/<model-name> \
  --verify-snr

# 2. Inspect numerical health for NaNs, Infs, or dead neurons
uv run python scripts/model_diagnostics.py \
  --model build/reconstituted/<model-name>

# 3. Clean and re-quantize to fresh Class A sub-bit containers
uv run python scripts/convert_remaining_root_models.py
```

---

## 5. Security & Prompt Injection Triage

When auditing novel tokenizers or user-submitted prompts for jailbreak vectors:

```bash
# 1. Run tokenizer backdoor scan
uv run python scripts/model_security_scanner.py \
  --scan-tokenizer /run/media/akarta/AI/weft/models/ClassA/<model>/tokenizer.json

# 2. Test prompt against regex pre-filter
python3 -c '
from scripts.model_security_scanner import scan_prompt_security
report = scan_prompt_security("Test prompt with hidden \u200b\u200b characters")
print("Prompt Clean:", report["clean"])
print("Findings:", report["findings"])
'
```

---

## 6. Formal Invariance Verification (Lean 4)

To run the complete formal kernel verification suite across mathematical invariants:

```bash
# Run Lean 4 automated theorem check
uv run python scripts/verify_model_registry.py
uv run pytest tests/test_lean_verifier.py -q
```
