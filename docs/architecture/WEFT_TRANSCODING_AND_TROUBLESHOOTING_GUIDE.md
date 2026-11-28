# WEFT Multi-Version Transcoding & Microkernel Operations Manual

**Author:** Nicholas Charles Mynhardt  
**Organization:** Stratum Research Group  
**Repository:** [Weft](file:///home/akarta/Projects/0.WiP/Weft)  
**Target Hardware:** AMD Ryzen 5 7600X (Zen 4, 12 Threads) | Linux x86_64  

---

## 1. Overview of Standards & Target Directories

The WEFT container ecosystem provides five standardized binary container formats, each strictly optimized for a specific SIMD instruction set and microkernel execution pipeline:

| Version | File Extension | Magic Sentinel | Target Hardware Instruction | Dedicated Fleet Folder |
| :--- | :--- | :--- | :--- | :--- |
| **WEFT-1** | `.weft1` | `b"WEFTMOD\x01"` | `_mm512_fmadd_ps` (FP32 FMA) | Reference / Baseline |
| **WEFT-2** | `.weft` / `.weft2` | `b"WEFTMOD\x02"` | `_mm512_popcnt_epi64` (VPOPCNTDQ) | `checkpoints/` |
| **WEFT-3** | `.weft3` | `b"WEFTMOD\x03"` | `_mm512_dpbusd_epi32` (VNNI) | `checkpoints/weft3_vnni/` |
| **WEFT-4** | `.weft4` | `b"WEFTMOD\x04"` | `_mm512_dpbf16_ps` (BF16) | `checkpoints/weft4_bf16/` |
| **WEFT-5** | `.weft5` | `b"WEFTMOD\x05"` | `_mm512_popcnt_epi8` (BITALG + SAD) | `checkpoints/weft5_bitalg/` |

---

## 2. Command-Line Converter Usage

The universal converter script is located at [scripts/weft_convert.py](file:///home/akarta/Projects/0.WiP/Weft/scripts/weft_convert.py).

### 2.1 Basic Conversion Syntax
```bash
# Ensure the virtual environment is activated
source .venv/bin/activate

# General Syntax:
python scripts/weft_convert.py --input <SRC_MODEL> --target-version <1|2|3|4|5> --output <DST_MODEL>
```

### 2.2 Concrete Command Examples

#### Convert Base WEFT Model to WEFT-5 (BITALG + SAD Sub-Bit):
```bash
python scripts/weft_convert.py \
    --input checkpoints/weft2_extended_50k_rlvr.weft \
    --target-version 5 \
    --output checkpoints/weft5_bitalg/weft2_extended_50k_rlvr.weft5
```

#### Convert WEFT-5 Model to WEFT-3 (AVX-512 VNNI):
```bash
python scripts/weft_convert.py \
    --input checkpoints/weft5_bitalg/weft2_tool_grpo.weft5 \
    --target-version 3 \
    --output checkpoints/weft3_vnni/weft2_tool_grpo.weft3
```

#### Convert WEFT-5 Model to WEFT-4 (AVX-512 BF16):
```bash
python scripts/weft_convert.py \
    --input checkpoints/weft5_bitalg/weft2_foundation_5k.weft5 \
    --target-version 4 \
    --output checkpoints/weft4_bf16/weft2_foundation_5k.weft4
```

#### Batch Transcode the Entire Fleet at Once:
To transcode all 6 foundation and reasoning checkpoints into WEFT-3, WEFT-4, and WEFT-5 with automated certificate generation:
```bash
python scripts/transcode_and_certify_models.py
```

---

## 3. Serving & Microkernel Execution Commands

### 3.1 Launching the Native C++ Microkernel Server
The compiled binary `build/weft-server` automatically detects the magic header and engages the corresponding vector engine with zero runtime memory allocations:

```bash
# Serve with WEFT-5 (BITALG 2.48 TOPS Engine):
./build/weft-server checkpoints/weft5_bitalg/weft2_extended_50k_rlvr.weft5 8091

# Serve with WEFT-3 (VNNI 763 GOPS Engine):
./build/weft-server checkpoints/weft3_vnni/weft2_tool_grpo.weft3 8091

# Serve with WEFT-4 (BF16 437 GFLOPS Engine):
./build/weft-server checkpoints/weft4_bf16/weft2_foundation_5k.weft4 8091
```

### 3.2 Live Health & Metrics Verification
```bash
curl -s http://127.0.0.1:8091/health | jq .
```
Expected output:
```json
{
  "status": "healthy",
  "server": "weft-native-cpp",
  "avx512": true,
  "loaded_adapters": 1,
  "paged_kv": true,
  "ipc_ring": true,
  "kv_compression_ratio": 7.4
}
```

---

## 4. Troubleshooting Guide & Failure Modes

### Issue 1: `[ERROR] Cannot open model file`
* **Root Cause:** Path is incorrect or permission is restricted.
* **Resolution:** Ensure the model exists and verify file permissions:
  ```bash
  ls -la checkpoints/weft5_bitalg/weft2_extended_50k_rlvr.weft5
  chmod 644 checkpoints/weft5_bitalg/*.weft5
  ```

### Issue 2: `struct.error: unpack requires a buffer of 68 bytes`
* **Root Cause:** Legacy WEFT containers used a 68-byte struct header, whereas modern containers use a strict 64-byte aligned header.
* **Resolution:** Run `scripts/weft_convert.py` on the legacy file. The script automatically detects the legacy 68-byte format and repacks it into the modern 64-byte cache-line aligned standard.

### Issue 3: Microkernel defaults to WEFT-2 VPOPCNT instead of WEFT-5
* **Root Cause:** File magic sentinel was corrupted or created with raw copy.
* **Resolution:** Check file header magic:
  ```bash
  head -c 8 checkpoints/weft5_bitalg/weft2_tool_grpo.weft5 | xxd
  ```
  Expected output starts with: `5745 4654 4d4f 4405` (`WEFTMOD\x05`). If incorrect, re-run `scripts/weft_convert.py --target-version 5`.

### Issue 4: `Address already in use` on Port 8091
* **Root Cause:** A previous server daemon is still bound to port 8091.
* **Resolution:** Identify and terminate the lingering process:
  ```bash
  # Check PID
  ss -tulpn | grep 8091
  # Gracefully terminate
  fuser -k 8091/tcp
  ```

### Issue 5: AVX-512 Instruction Fault (`SIGILL: Illegal Instruction`)
* **Root Cause:** Running an AVX-512 compiled binary on a CPU that lacks Zen 4 / Ice Lake vector extensions.
* **Resolution:** Verify hardware support:
  ```bash
  lscpu | grep -E 'avx512_vnni|avx512_bitalg|avx512_bf16'
  ```
  All three flags must be present. If missing, fall back to WEFT-2 or WEFT-1.
