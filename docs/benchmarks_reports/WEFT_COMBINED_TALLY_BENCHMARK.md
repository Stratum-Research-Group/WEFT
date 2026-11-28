# Combined Tally Benchmark: WEFT-1 Through WEFT-5 Side-by-Side

**Benchmark Date:** 2026-11-27  
**Host Architecture:** AMD Ryzen 5 7600X (Zen 4, 6 Cores / 12 Hardware Threads)  
**Standardized Workload:** $4096 \times 4096$ Matrix-Vector GEMV ($33.55\times 10^6$ Multiply-Accumulate Operations per iteration, 500 iterations)  
**Thread Discipline:** OpenMP static affinity across all 12 hardware threads  
**Container Specification:** [docs/specs/WEFT1_TO_WEFT5_STANDARDS_SPECIFICATION.md](file:///home/akarta/Projects/0.WiP/Weft/docs/specs/WEFT1_TO_WEFT5_STANDARDS_SPECIFICATION.md)  
**Benchmark Source:** [benchmarks/bench_weft_suite_combined_tally.cpp](file:///home/akarta/Projects/0.WiP/Weft/benchmarks/bench_weft_suite_combined_tally.cpp)  

---

## 1. Complete Combined Tally Table

| Version Standard | Container Magic | Target SIMD Instruction | Data Precision | Memory Footprint | Latency ($\mu\text{s}$) | Effective Throughput | Speedup vs WEFT-1 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **WEFT-1** | `WEFTMOD\x01` | `_mm512_fmadd_ps` | 32-bit Float (FP32) | 64 MB | $2,679.76\ \mu\text{s}$ | 12.52 GFLOPS | **$1.00\times$** (Baseline) |
| **WEFT-2** | `WEFTMOD\x02` | `_mm512_popcnt_epi64` | 1-bit Quadword Bitboard | 2 MB | $98.66\ \mu\text{s}$ | 340.10 GOPS | **$27.16\times$** |
| **WEFT-3** | `WEFTMOD\x03` | `_mm512_dpbusd_epi32` | 8-bit / 4-bit Signed Int (VNNI) | 16 MB | $43.98\ \mu\text{s}$ | 763.01 GOPS | **$60.94\times$** |
| **WEFT-4** | `WEFTMOD\x04` | `_mm512_dpbf16_ps` | 16-bit Brain Float (BF16) | 32 MB | $129.17\ \mu\text{s}$ | 259.77 GFLOPS | **$20.75\times$** |
| **WEFT-5** | `WEFTMOD\x05` | `_mm512_popcnt_epi8` | 1-bit Byte-Tiled Bitboard + SAD | 2 MB | **$13.50\ \mu\text{s}$** | **2,485.19 GOPS (2.49 TOPS)** | **$198.47\times$** |

---

## 2. Technical Commentary on the Progression

1. **Memory Compression Ratio:**
   * **WEFT-1 (FP32):** $64\text{ MB}$ memory footprint per $4096\times 4096$ matrix, exceeding Zen 4's $32\text{ MB}$ L3 cache and bottlenecking on DDR5 RAM bandwidth ($2.68\text{ ms}$).
   * **WEFT-2 & WEFT-5 (Sub-Bit Bitboard):** $2\text{ MB}$ footprint (**$32\times$ memory reduction**), fitting entirely inside the CPU's ultra-low latency L2/L3 cache hierarchy.

2. **Compute Efficiency Progression:**
   * **WEFT-3 (AVX-512 VNNI):** Achieving **$763.01\text{ GOPS}$** with $43.98\ \mu\text{s}$ latency by computing 64 int8 multiplications per clock cycle directly into 32-bit registers, ideal for real-time paged KV-cache attention.
   * **WEFT-4 (AVX-512 BF16):** Delivering **$259.77\text{ GFLOPS}$** with native 16-bit brain float dot products without float upcast instructions.
   * **WEFT-5 (AVX-512 BITALG + SAD):** Breaking **$2.48\text{ TOPS}$ ($198.47\times$ speedup)** on a consumer 6-core processor. Evaluating 64 parallel byte popcounts combined with sum-of-absolute-differences (`_mm512_sad_epu8`) eliminates all integer accumulator pipeline bubbles.
