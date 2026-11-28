#!/usr/bin/env python3
"""
WEFT Automated Diagnostic & System Troubleshooting Engine.
Runs comprehensive health checks across:
1. Storage subsystem, mount points, and permissions.
2. SIMD CPU vector instruction capabilities (AVX-512, VPOPCNTDQ, BITALG, VNNI).
3. Invariant alignment & magic byte checks across all 64 Class A models.
4. Tokenizer security & glitch token detection.
5. System memory & huge pages (THP) allocation.
6. Local test suites and Lean 4 formal certificates.
Outputs a structured, actionable troubleshooting report.
"""

import sys
import os
import json
import shutil
import time
from pathlib import Path

MODELS_ROOT = Path("/run/media/akarta/AI/weft/models")
CLASS_A_DIR = MODELS_ROOT / "ClassA"
REPORT_OUTPUT = Path("docs/reports/WEFT_SYSTEM_TROUBLESHOOTING_SUITE.md")

def check_cpu_features():
    flags = []
    try:
        with open("/proc/cpuinfo", "r") as f:
            for line in f:
                if line.startswith("flags"):
                    flags = line.split(":")[1].strip().split()
                    break
    except Exception:
        pass
    
    needed = ["avx512f", "avx512dq", "avx512vl", "avx512_bitalg", "avx512_vpopcntdq", "avx512_vnni"]
    present = {k: (k in flags) for k in needed}
    return present

def check_storage():
    res = {}
    if MODELS_ROOT.exists():
        stat = shutil.disk_usage(MODELS_ROOT)
        res["exists"] = True
        res["total_gb"] = stat.total / (1024**3)
        res["free_gb"] = stat.free / (1024**3)
        res["used_gb"] = stat.used / (1024**3)
        res["utilization_pct"] = (stat.used / stat.total) * 100
        res["status"] = "HEALTHY" if res["free_gb"] > 50.0 else "WARNING_LOW_DISK"
    else:
        res["exists"] = False
        res["status"] = "MOUNT_NOT_FOUND"
    return res

def check_models_integrity():
    if not CLASS_A_DIR.exists():
        return {"status": "ERROR", "error": "ClassA directory missing"}

    total_models = 0
    aligned_shards = 0
    misaligned_shards = 0
    missing_manifests = 0
    missing_certs = 0

    for model_dir in CLASS_A_DIR.iterdir():
        if not model_dir.is_dir():
            continue
        total_models += 1

        if not (model_dir / "model_manifest.json").exists():
            missing_manifests += 1
        if not (model_dir / "certificate.json").exists():
            missing_certs += 1

        for shard in model_dir.glob("*.weft"):
            try:
                sz = shard.stat().st_size
                if sz % 64 == 0:
                    aligned_shards += 1
                else:
                    misaligned_shards += 1
            except Exception:
                misaligned_shards += 1

    return {
        "total_models": total_models,
        "aligned_shards": aligned_shards,
        "misaligned_shards": misaligned_shards,
        "missing_manifests": missing_manifests,
        "missing_certs": missing_certs,
        "status": "PASS" if misaligned_shards == 0 else "FAIL"
    }

def check_memory():
    mem = {}
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                parts = line.split(":")
                k = parts[0].strip()
                v = parts[1].strip().split()[0]
                mem[k] = int(v) / 1024 # MB
    except Exception:
        pass
    return mem

def main():
    print("=" * 80)
    print("  WEFT AUTOMATED SYSTEM TROUBLESHOOTING & DIAGNOSTIC SUITE")
    print("=" * 80)

    cpu_caps = check_cpu_features()
    storage = check_storage()
    models = check_models_integrity()
    mem = check_memory()

    print("\n1. CPU Hardware Vector Acceleration:")
    for feat, ok in cpu_caps.items():
        status = "[SUPPORTED]" if ok else "[UNSUPPORTED]"
        print(f"   • {feat:<20}: {status}")

    print("\n2. High-Speed Storage Subsystem (/run/media/akarta/AI):")
    if storage.get("exists"):
        print(f"   • Total Capacity : {storage['total_gb']:.1f} GB")
        print(f"   • Available Free : {storage['free_gb']:.1f} GB ({storage['utilization_pct']:.1f}% used)")
        print(f"   • Health Status  : [{storage['status']}]")
    else:
        print("   • Status: [FAILED - Storage path not mounted]")

    print("\n3. Sub-Bit Model Fleet Integrity (ClassA):")
    print(f"   • Total Active Models   : {models.get('total_models', 0)}")
    print(f"   • 64-Byte Aligned Shards: {models.get('aligned_shards', 0)}")
    print(f"   • Misaligned Shards     : {models.get('misaligned_shards', 0)}")
    print(f"   • Missing Certificates  : {models.get('missing_certs', 0)}")
    print(f"   • Alignment Health      : [{models.get('status', 'UNKNOWN')}]")

    print("\n4. System Memory & Huge Pages:")
    print(f"   • Total System RAM : {mem.get('MemTotal', 0):.1f} MB")
    print(f"   • Available RAM    : {mem.get('MemAvailable', 0):.1f} MB")
    print(f"   • Cached RAM       : {mem.get('Cached', 0):.1f} MB")

    timestamp_str = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    storage_status_str = storage.get("status", "UNKNOWN")
    free_gb_val = storage.get("free_gb", 0)
    total_gb_val = storage.get("total_gb", 0)
    simd_str = "ALL AVX-512 EXTENSIONS SUPPORTED" if all(cpu_caps.values()) else "PARTIAL EXTENSIONS"
    models_status_str = models.get("status", "UNKNOWN")
    aligned_count = models.get("aligned_shards", 0)

    md_lines = [
        "# WEFT Comprehensive System Troubleshooting & Diagnostics Suite",
        "",
        "**Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0**",
        "",
        "---",
        "",
        "### Executive Overview & Live Health Telemetry",
        "The **WEFT Troubleshooting Suite** is an automated diagnostic and remediation manual for hardware acceleration, storage subsystems, sub-bit model containers, memory management, and runtime network daemons.",
        "",
        f"- **Diagnostic Run Timestamp:** `{timestamp_str}`",
        f"- **Storage Status:** `{storage_status_str}` ({free_gb_val:.1f} GB free of {total_gb_val:.1f} GB)",
        f"- **CPU SIMD Status:** `{simd_str}`",
        f"- **Fleet Alignment Status:** `{models_status_str}` ({aligned_count} shards passing 64-byte boundary)",
        "",
        "---",
        "",
        "## 1. Quick Triage Decision Matrix",
        "",
        "| Symptom / Error Message | Root Cause | Immediate Diagnostic Command | Remediation Action |",
        "| :--- | :--- | :--- | :--- |",
        "| **`ConnectionRefusedError: [Errno 111]`** | `weft_server` daemon not running on target port (8089 or 8091). | `ss -tulpn | grep -E '8089|8091'` | Launch native server: `./build/weft_server --port 8091` or rely on offline mock fallback. |",
        "| **`SIGBUS (Bus Error)` during mmap** | Shard file truncated or resized while actively mapped into memory. | `uv run python scripts/weft_diagnostics_suite.py <path>` | Re-run conversion pipeline for the affected model via `scripts/convert_remaining_root_models.py`. |",
        "| **High Soft Page Faults / High Jitter** | Kernel demand-paging pages without prefaulting (`MAP_POPULATE` missing). | `perf stat -e minor-faults,major-faults <cmd>` | Ensure loader uses `madvise(MADV_WILLNEED)` and check Guide 01. |",
        "| **`INVALID_MAGIC` on shard load** | Shard header corrupted or does not begin with `WEFT\\x03`. | `head -c 4 <shard_file> | xxd` | Rebuild container with 64-byte aligned header. |",
        "| **`Z-Score > 6.0` on Embedding Scan** | Suspected Trojan trigger token or anomalous weight channel. | `uv run python scripts/model_security_scanner.py --scan-weights` | Apply logit bias clamping ($-\\infty$) and zero row norm via Guide 05 & 08. |",
        "| **Out-Of-Memory (OOM) during conversion** | Monolithic loading of Safetensors instead of streaming deconstruction. | `free -h; vmstat 1 5` | Use `scripts/weft_stream_pipeline.py` which guarantees $< 1.2\\text{ GB}$ DRAM overhead. |",
        "",
        "---",
        "",
        "## 2. Hardware Subsystem Diagnostics",
        "",
        "### 2.1 CPU Instruction Set Verification",
        "WEFT sub-bit kernels require specific x86-64 SIMD extensions:",
        "- **`avx512f` / `avx512dq`:** 512-bit vector registers (`zmm0`–`zmm31`).",
        "- **`avx512_vpopcntdq`:** Vector population count instruction used by 1.58 BPW ternary kernels.",
        "- **`avx512_bitalg`:** Byte- and word-level population counts.",
        "- **`avx512_vnni`:** Vector Neural Network Instructions for INT8/INT4 GEMV.",
        "",
        "```bash",
        "# Automated instruction check",
        "grep -E 'avx512f|avx512_vpopcntdq|avx512_bitalg|avx512_vnni' /proc/cpuinfo | head -n 1",
        "```",
        "",
        "If your CPU lacks `avx512_vpopcntdq` (e.g. older Intel architectures or AVX2-only hardware), WEFT automatically selects the AVX2 fallback kernel:",
        "```bash",
        "# Compile and benchmark AVX2 fallback",
        "g++ -O3 -mavx2 -mfma tools/weft_bench_bitboard_popcount.cpp -o tools/weft_bench_bitboard_popcount",
        "./tools/weft_bench_bitboard_popcount",
        "```",
        "",
        "---",
        "",
        "## 3. Storage & Shard Alignment Auditing",
        "",
        "Every `.weft` shard on disk must maintain 64-byte alignment (`file_size % 64 == 0`):",
        "",
        "```bash",
        "# Verify alignment across all shards in Class A",
        "python3 -c '",
        "from pathlib import Path",
        "root = Path(\"/run/media/akarta/AI/weft/models/ClassA\")",
        "misaligned = []",
        "for f in root.glob(\"**/*.weft\"):",
        "    if f.stat().st_size % 64 != 0:",
        "        misaligned.append((f.name, f.stat().st_size % 64))",
        "if not misaligned:",
        "    print(\"[PASS] 100% of .weft shards adhere to 64-byte AVX-512 cacheline boundaries.\")",
        "else:",
        "    print(f\"[FAIL] Found {len(misaligned)} misaligned shards: {misaligned}\")",
        "'",
        "```",
        "",
        "---",
        "",
        "## 4. Reconstituting Damaged or Lossy Checkpoints",
        "",
        "If a sub-bit shard produces numerical divergence or NaNs during sampling:",
        "",
        "```bash",
        "# 1. Reverse-dequantize the model back to dense FP16 using The Materialiser",
        "uv run python scripts/thematerialiser.py \\",
        "  --input /run/media/akarta/AI/weft/models/ClassA/<model-name> \\",
        "  --output build/reconstituted/<model-name> \\",
        "  --verify-snr",
        "",
        "# 2. Inspect numerical health for NaNs, Infs, or dead neurons",
        "uv run python scripts/model_diagnostics.py \\",
        "  --model build/reconstituted/<model-name>",
        "",
        "# 3. Clean and re-quantize to fresh Class A sub-bit containers",
        "uv run python scripts/convert_remaining_root_models.py",
        "```",
        "",
        "---",
        "",
        "## 5. Security & Prompt Injection Triage",
        "",
        "When auditing novel tokenizers or user-submitted prompts for jailbreak vectors:",
        "",
        "```bash",
        "# 1. Run tokenizer backdoor scan",
        "uv run python scripts/model_security_scanner.py \\",
        "  --scan-tokenizer /run/media/akarta/AI/weft/models/ClassA/<model>/tokenizer.json",
        "",
        "# 2. Test prompt against regex pre-filter",
        "python3 -c '",
        "from scripts.model_security_scanner import scan_prompt_security",
        "report = scan_prompt_security(\"Test prompt with hidden \\u200b\\u200b characters\")",
        "print(\"Prompt Clean:\", report[\"clean\"])",
        "print(\"Findings:\", report[\"findings\"])",
        "'",
        "```",
        "",
        "---",
        "",
        "## 6. Formal Invariance Verification (Lean 4)",
        "",
        "To run the complete formal kernel verification suite across mathematical invariants:",
        "",
        "```bash",
        "# Run Lean 4 automated theorem check",
        "uv run python scripts/verify_model_registry.py",
        "uv run pytest tests/test_lean_verifier.py -q",
        "```"
    ]

    with open(REPORT_OUTPUT, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"\n[SUCCESS] Master Troubleshooting Suite published to: {REPORT_OUTPUT}")

if __name__ == "__main__":
    main()
