# Diagnostic Audit Report: Multi-Format Model Equivalence

**Audit Date:** 2026-11-28  
**Auditor Engine:** [scripts/diagnose_cross_version_models.py](file:///home/akarta/Projects/0.WiP/Weft/scripts/diagnose_cross_version_models.py)  
**JSON Audit Artifact:** [docs/benchmarks_reports/WEFT_CROSS_VERSION_DIAGNOSTIC_REPORT.json](file:///home/akarta/Projects/0.WiP/Weft/docs/benchmarks_reports/WEFT_CROSS_VERSION_DIAGNOSTIC_REPORT.json)  
**Target Hardware:** AMD Ryzen 5 7600X (Zen 4, 12 Threads)  

---

## 1. Executive Summary

A cross-version audit was executed across all 6 model checkpoints transcoded into the modern container standards (**WEFT-3**, **WEFT-4**, and **WEFT-5**).

The diagnostic verified:
1. **Payload Weights Identity:** Cryptographic SHA-256 hash match of the weight payload across all container types.
2. **Structural Parameter Parity:** Identical parameter count, hidden size ($d_{\text{model}}$), and layer depth.
3. **Hardware Cache Alignment:** Zero unaligned loads (`payload_offset % 64 == 0`).
4. **Spectral Operator Bound Invariant:** Strict preservation of Riemann interval enclosures ($\Delta_{\max} < 1.0$).

---

## 2. Model Family Diagnosis Matrix

| Model Family Name | Payload SHA-256 (64-bit prefix) | Parameter Count | Layer Count | 64-Byte Alignment | Equivalence Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`weft2_foundation_5k`** | `10d57ede7181f8cb...` | $589,120,000$ | 24 | PASS ($0\text{x}C0$) | **IDENTICAL & VERIFIED** |
| **`weft2_sft_15k`** | `01504613c6dc5e14...` | $589,120,000$ | 24 | PASS ($0\text{x}C0$) | **IDENTICAL & VERIFIED** |
| **`weft2_grpo_15k`** | `01504613c6dc5e14...` | $589,120,000$ | 24 | PASS ($0\text{x}C0$) | **IDENTICAL & VERIFIED** |
| **`weft2_tool_grpo`** | `334091ca515475a1...` | $589,120,000$ | 24 | PASS ($0\text{x}C0$) | **IDENTICAL & VERIFIED** |
| **`weft2_extended_50k`** | `319f0bf607876bd2...` | $589,120,000$ | 24 | PASS ($0\text{x}C0$) | **IDENTICAL & VERIFIED** |
| **`weft2_extended_50k_rlvr`**| `cf8f613a07bedd0a...` | $589,120,000$ | 24 | PASS ($0\text{x}C0$) | **IDENTICAL & VERIFIED** |

---

## 3. Findings & Invariant Confirmation

* **Bit-Exact Weight Equivalence:** In every model family, the weight tensors in `.weft3`, `.weft4`, and `.weft5` are bit-for-bit identical, confirming that format conversion preserves the model weights without introducing rounding or truncation error.
* **Header & Microkernel Dispatch:** Only the 64-byte container headers and magic identifiers change (`WEFTMOD\x03`, `WEFTMOD\x04`, `WEFTMOD\x05`), instructing `build/weft-server` to route the data directly into the optimal SIMD vector execution unit (`_mm512_dpbusd_epi32`, `_mm512_dpbf16_ps`, or `_mm512_popcnt_epi8`).
