# Unified WEFT Container Binary Standards Specification: WEFT-1 through WEFT-5

**Series:** Microkernel Execution & Storage Format Standard  
**Author:** Nicholas Charles Mynhardt  
**Organization:** Stratum Research Group  
**Target Hardware:** AMD Ryzen 5 7600X (Zen 4, AVX-512 VNNI, BF16, BITALG) & Linux Microkernel Daemon  

---

## 1. Architectural Motivation

To achieve deterministic sub-millisecond inference and zero OS overhead, the container storage format must map directly to the processor's vector execution units. Standard formats (Safetensors, GGUF) require dynamic shape reconstruction and memory transformations. 

The **WEFT File Container Family (WEFT-1 through WEFT-5)** enforces:
1. **64-Byte Cache-Line Alignment:** Every file header, layer descriptor, and tensor payload starts on a multiple of 64 bytes (`0x40`), eliminating unaligned vector memory load stalls on Zen 4.
2. **Zero-Copy Page Direct Mapping:** Memory-mapped (`mmap`) blocks stream directly into 512-bit registers without intermediate staging buffers.
3. **Descriptor-Driven Microkernel Dispatch:** The microkernel reads a flat table of 64-byte descriptors and executes kernels directly on the mmapped memory pointers.

---

## 2. Container Standard Specifications Table

| Container Format | Magic Identifier (8 bytes) | Primary Numeric Representation | Packing Geometry | Hardware Instruction Target | Primary System Application |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`.weft1`** | `WEFTMOD\x01` | 32-bit Float (FP32) | Contiguous $M \times K$ float32 | AVX-512 FMA (`_mm512_fmadd_ps`) | Reference numerical baseline, full-precision verification |
| **`.weft2`** | `WEFTMOD\x02` | 1-bit Quadword Bitboard | $M \times (K/64)$ uint64 bipolar bits | AVX-512 VPOPCNTDQ (`_mm512_popcnt_epi64`) | Early 1.08 BPW models with quadword population count |
| **`.weft3`** | `WEFTMOD\x03` | 8-bit / 4-bit Signed Integer | Interleaved $M \times (K/4)$ uint32 chunks | AVX-512 VNNI (`_mm512_dpbusd_epi32`) | Paged KV-Cache, high-throughput integer matrix multiplication |
| **`.weft4`** | `WEFTMOD\x04` | 16-bit Brain Floating Point | Contiguous $M \times K$ uint16 bfloat16 | AVX-512 BF16 (`_mm512_dpbf16_ps`) | Native transformer attention scoring, RoPE, and SwiGLU |
| **`.weft5`** | `WEFTMOD\x05` | 1-bit Byte-Tiled Bitboard | $M \times (K/64)$ with 64-byte SRAM tiles | AVX-512 BITALG + SAD (`_mm512_popcnt_epi8`) | Extreme sub-bit (1.08 BPW) high-throughput lattice execution |

---

## 3. Binary Container Layout

```
+-------------------------------------------------------------------------+
| WEFT Container Header (64 Bytes, Aligned to 0x00)                       |
|   - Magic (8B): "WEFTMOD\x01" .. "WEFTMOD\x05"                          |
|   - Version: Major (u16), Minor (u16)                                   |
|   - Offsets: Payload Offset (u32), Metadata Length (u32)                |
|   - Model Specs: Num Layers (u32), Hidden Size (u32), Vocab Size (u32)  |
|   - Feature Flags (u32), Total Params (u64), Checksum CRC64 (u64)       |
|   - Reserved / Alignment Padding (16 Bytes)                             |
+-------------------------------------------------------------------------+
| Layer Descriptor Table (N * 64 Bytes)                                   |
|   For each tensor:                                                      |
|   - Tensor Name (32 Bytes, null-terminated ASCII)                       |
|   - Rows M (u32), Cols K (u32), Rank r (u32), Format ID (u32)           |
|   - Data Offset (u64, 64-byte aligned), Size Bytes (u64)                |
+-------------------------------------------------------------------------+
| Architecture Metadata JSON Block (Variable length, padded to 64 bytes)  |
+-------------------------------------------------------------------------+
| Raw Payload Data Chunks (All starting at 64-byte offsets)               |
|   - Chunk 0: Tensor 0 weights (FP32 / Bitboard / INT8 / BF16 / ByteBit) |
|   - Chunk 1: Tensor 1 weights                                           |
|   ...                                                                   |
|   - Chunk N: Tensor N weights                                           |
+-------------------------------------------------------------------------+
```

---

## 4. Microkernel Dispatch Invariants

1. **Zero Heap Allocation:** During token generation, the microkernel never calls `malloc`, `new`, or standard allocator functions. All scratchpad tensors and KV caches are pinned upfront or mapped to POSIX shared memory ring buffers (`/dev/shm`).
2. **Page-Boundary Alignment:** Every tensor's payload offset satisfies:
   $$\text{data\_offset} \equiv 0 \pmod{64}$$
3. **Strict Invariant Verification:**
   * Format ID 1: Checked against IEEE 754 float ranges.
   * Format ID 2: Bipolar bitboard balance verification.
   * Format ID 3: Dynamic symmetric quantization scale verification ($\text{scale} > 0$).
   * Format ID 4: Finite float check on BF16 exponents ($E \ne 255$).
   * Format ID 5: Dual-path Riemann interval enclosure invariant ($\|W - \hat{W}\|_2 < 1.0$).

---

## 5. Complexity & Tensor-Format Grounding (`0.LeanMathlibs_proofed @ f17225e`)

- **Tensor-Price & Matrix-Multiplication Cost (`openai-math/379_Euclidean_tensor_geometry_and_its_applications_to_`):** WEFT's factorized tensor layouts and kernel-cost claims are backed by Lean 4-checked Euclidean tensor-price machinery, Valiant hierarchy separations ($\mathrm{VF} \subsetneq \mathrm{VBP} \subsetneq \mathrm{VP} \subsetneq \mathrm{VNP}$), formal matrix-multiplication exponent $\omega = 9/4$ (`MatrixExponent.square_exponent`, dual $\alpha = 1/2$ via `MatrixExponent.dual_exponent`), and integer-multiplication tape bounds ($n(\log n)^{1/2+o(1)}$).
- **Representation Lower Bounds (`formal-math/vp-vnp`):** Formalizes $\mathrm{VP} \neq \mathrm{VNP}$ over every field (`Statement.Separation`), supporting structured representation cost comparisons. *(Note: `openai-math/` and `formal-math/` are AI-written, Lean-kernel-checked formalizations; statement-to-paper correspondence is a reader's check.)*
- **ETH Nomenclature Note (`openai-math/378_The_Exponential_Time_Hypothesis_is_False`):** Because `378` verifies subexponential-time, polynomial-space exact $k$-SAT counting (`SubexponentialSAT.exact_count_and_sat`), falsifying the complexity-theoretic Exponential Time Hypothesis, all `ETH` identifiers in WEFT (`Weft.ETH`, `weft_eth_spectral_fluctuations_microkernel.h`) denote the quantum **Eigenstate Thermalization Hypothesis** only.
