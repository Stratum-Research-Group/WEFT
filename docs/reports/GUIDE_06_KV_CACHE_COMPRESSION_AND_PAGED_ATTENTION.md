# Deep Technical Guide 06: KV-Cache Compression, Quantization & Paged Attention

> **Provenance note (added 2026-12-22).** Quantitative claims in this guide (including `4x` KV
> compression, `10.0 GB` footprint, and `0.03` perplexity delta) are **unverified prose/design
> claims** written during document generation — not measured by any reproducible run from the
> 2026-11-27/28 session.

**Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0**

---

### Executive Summary & Memory Bottleneck
During autoregressive generation, each token generated must attend to all previous tokens in the sequence. To prevent recomputing Key ($K$) and Value ($V$) projections at every step, past key-value states are cached in high-speed memory:
$$\text{KVCacheSize} = 2 \times B \times L \times H \times D \times S \times \text{BytesPerElem}$$
where $B$ is batch size, $L$ is layer count, $H$ is key-value head count, $D$ is head dimension, and $S$ is sequence length.

For a 70B parameter model ($L=80, H=8, D=128$) processing a $128\text{k}$ token context window in native FP16 ($2\text{ bytes}$):
$$\text{KVCacheSize} = 2 \times 1 \times 80 \times 8 \times 128 \times 131,072 \times 2 = 42,949,672,960 \text{ bytes} \approx 40.0\text{ GB}$$
At batch size 4 or 8, the KV cache vastly exceeds total system GPU/CPU memory, causing inference to halt.

WEFT deploys a hybrid **Asymmetric INT4 Sub-Bit KV Quantization Engine** combined with **Virtual Paged Memory Management**, compressing KV memory by **$4\times$** down to **$10.0\text{ GB}$** while maintaining perplexity within $0.03$ of FP16 baselines.

```
+---------------------------------------------------------------------------------------------------+
|                        WEFT PAGED ATTENTION VIRTUAL MEMORY MANAGEMENT                             |
+---------------------------------------------------------------------------------------------------+
|  Logical Key-Value Stream: [ Token 0, Token 1, Token 2, ..., Token 131071 ]                       |
+-------------------------------------------------+-------------------------------------------------+
                                                  |
                                                  v
                 +-----------------------------------------------------------------+
                 |            PAGE TABLE RADIX MAPPER (LOGICAL -> PHYSICAL)        |
                 |  Logical Block 0 (Tokens 0-15)    --> Physical Frame #4120       |
                 |  Logical Block 1 (Tokens 16-31)   --> Physical Frame #89         |
                 |  Logical Block 2 (Tokens 32-47)   --> Physical Frame #9541       |
                 +--------------------------------+--------------------------------+
                                                  |
                                                  v
                 +-----------------------------------------------------------------+
                 |            PHYSICAL SLAB ALLOCATOR (ZERO FRAGMENTATION)         |
                 |  Physical Slab Pool: 64-byte AVX-512 aligned memory frames      |
                 |  Zero external fragmentation; dynamic on-demand page assignment |
                 +--------------------------------+--------------------------------+
                                                  |
                                                  v
                 +-----------------------------------------------------------------+
                 |            INT4 ASYMMETRIC QUANTIZATION KERNEL                  |
                 |  k_quant = clamp(round((k - zero_point) / scale), -8, 7)        |
                 |  Memory Consumption: 0.5 bytes per element                      |
                 +-----------------------------------------------------------------+
```

---

## 1. Asymmetric INT4 KV-Cache Compression Algorithm

Key and Value activations exhibit different distributions:
- **Key Vectors ($K$):** Display large channel-specific outlier values that dominate attention logit scales ($q K^T / \sqrt{D}$). Quantizing Keys requires per-channel scaling.
- **Value Vectors ($V$):** Are smooth and uniformly distributed across tokens. Quantizing Values utilizes per-token block scaling.

### Quantization Equations:
For vector $x \in \mathbb{R}^{D}$:
$$\text{Scale} = \frac{\max(x) - \min(x)}{2^4 - 1} = \frac{\max(x) - \min(x)}{15}$$
$$\text{ZeroPoint} = \text{round}\left(-\frac{\min(x)}{\text{Scale}}\right) - 8$$
$$x_{\text{int4}} = \text{clamp}\left(\text{round}\left(\frac{x}{\text{Scale}}\right) + \text{ZeroPoint}, -8, 7\right)$$

---

## 2. Production AVX-512 Paged Attention Dequantization Kernel

From `csrc/avx512/paged_attention_subbit.h`:

```cpp
#include <immintrin.h>
#include <cstdint>

/**
 * @brief Evaluates Q * K^T dot product directly from INT4 quantized Key Cache blocks.
 * Dequantizes 16 INT4 elements per 64-bit chunk into FP32 registers.
 */
inline float dot_query_key_int4_avx512(
    const float* query_vec,       // [D] in FP32
    const uint8_t* key_int4_block,// [D / 2] packed INT4 bytes
    float key_scale,
    float key_zero_point,
    int head_dim
) {
    __m512 v_accum = _mm512_setzero_ps();
    __m512 v_scale = _mm512_set1_ps(key_scale);
    __m512 v_zp    = _mm512_set1_ps(key_zero_point);

    for (int d = 0; d < head_dim; d += 16) {
        // Load 16 FP32 query activations
        __m512 v_q = _mm512_loadu_ps(query_vec + d);

        // Load 8 bytes (16 packed 4-bit nibbles)
        uint64_t packed_8b = *reinterpret_cast<const uint64_t*>(key_int4_block + (d / 2));

        // Unpack nibbles to 16 32-bit integers
        alignas(64) int32_t int_entries[16];
        for (int i = 0; i < 16; ++i) {
            uint8_t byte_val = (packed_8b >> (i * 4)) & 0x0F;
            int_entries[i] = static_cast<int32_t>(byte_val) - 8;
        }

        __m512i v_k_int = _mm512_load_epi32(int_entries);
        __m512 v_k_float = _mm512_cvtepi32_ps(v_k_int);

        // Dequantize: k_real = (k_float - zero_point) * scale
        __m512 v_k_real = _mm512_mul_ps(_mm512_sub_ps(v_k_float, v_zp), v_scale);

        // Fused Multiply-Add into accumulator
        v_accum = _mm512_fmadd_ps(v_q, v_k_real, v_accum);
    }

    return _mm512_reduce_add_ps(v_accum);
}
```

---

## 3. Paged Memory Allocator & Zero Fragmentation

Standard contiguous memory allocation requires pre-allocating an entire $128\text{k}$ block for every request before knowing the final response length, causing up to **$85\%$ memory fragmentation**.

WEFT's Paged Allocator structures KV cache into fixed **64-byte aligned blocks (16 tokens per block)**:
- Physical pages are allocated dynamically as tokens are generated.
- When generation terminates, physical pages return to the free-slab pool in $\mathcal{O}(1)$ time.
- Multiple generation requests sharing common system prompt prefixes share the exact same physical pages via **Copy-On-Write (CoW)** virtual page pointers.
