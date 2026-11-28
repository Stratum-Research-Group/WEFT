#pragma once
#include <cstdint>
#include <vector>
#include <cstring>
#include <immintrin.h>

namespace weft5 {

/**
 * WEFT-5: AVX-512 VPOPCNTDQ + BITALG Accelerated Sub-Bit Bitboard Kernels
 * Target Architecture: Zen 4 / Zen 5 / Ice Lake / Sapphire Rapids
 * Hardware Instructions:
 *   - _mm512_popcnt_epi64 (VPOPCNTDQ)
 *   - _mm512_popcnt_epi16 / _mm512_popcnt_epi8 (BITALG)
 *   - _mm512_bitshuffle_epi64_mask (BITALG)
 *
 * In WEFT sub-bit quantization (1.08 BPW), weights are packed as binary/ternary
 * bitboards where dot products map to vector XNOR followed by fine-grained population count.
 * While WEFT-2 performed 64-bit chunk popcounts, WEFT-5 uses BITALG's byte-level popcounts
 * (_mm512_popcnt_epi8) and parallel byte-level reductions, avoiding 64-bit integer addition bottlenecks.
 */

// Compute Hamming dot-product using AVX-512 VPOPCNTDQ (64-bit quadword lanes)
inline int64_t dot_product_vpopcntdq_avx512(const uint64_t* a_bits, const uint64_t* b_bits, int64_t num_u64) {
    __m512i accum = _mm512_setzero_si512();
    int64_t i = 0;

    for (; i + 8 <= num_u64; i += 8) {
        __m512i va = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(a_bits + i));
        __m512i vb = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(b_bits + i));
        __m512i vxnor = _mm512_ternarylogic_epi64(va, vb, va, 0x99); // XNOR: NOT(va XOR vb)
        __m512i vcnt = _mm512_popcnt_epi64(vxnor);
        accum = _mm512_add_epi64(accum, vcnt);
    }

    uint64_t lanes[8];
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(lanes), accum);
    int64_t total = 0;
    for (int k = 0; k < 8; ++k) total += lanes[k];

    for (; i < num_u64; ++i) {
        total += _mm_popcnt_u64(~(a_bits[i] ^ b_bits[i]));
    }
    return total;
}

// Compute Hamming dot-product using AVX-512 BITALG (_mm512_popcnt_epi8) + SAD horizontal reduction
inline int64_t dot_product_bitalg_avx512(const uint64_t* a_bits, const uint64_t* b_bits, int64_t num_u64) {
    __m512i accum = _mm512_setzero_si512();
    const __m512i zero = _mm512_setzero_si512();
    int64_t i = 0;

    for (; i + 8 <= num_u64; i += 8) {
        __m512i va = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(a_bits + i));
        __m512i vb = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(b_bits + i));
        // Single-cycle ternary logic: 0x99 computes ~(va ^ vb)
        __m512i vxnor = _mm512_ternarylogic_epi64(va, vb, va, 0x99);
        
        // BITALG: Counts set bits in every single 8-bit byte (64 bytes in parallel!)
        __m512i byte_popcnt = _mm512_popcnt_epi8(vxnor);

        // Sum absolute differences against zero accumulates 8 bytes into 64-bit integers with zero latency overhead
        __m512i sad = _mm512_sad_epu8(byte_popcnt, zero);
        accum = _mm512_add_epi64(accum, sad);
    }

    uint64_t lanes[8];
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(lanes), accum);
    int64_t total = 0;
    for (int k = 0; k < 8; ++k) total += lanes[k];

    for (; i < num_u64; ++i) {
        total += _mm_popcnt_u64(~(a_bits[i] ^ b_bits[i]));
    }
    return total;
}

// Batch Sub-Bit Bitboard GEMV: Matrix [M, K/64] (uint64) x Vector [K/64] (uint64) -> [M] (float32)
inline void gemv_weft5_subbit_avx512(
    const uint64_t* bitboard_matrix,
    const uint64_t* x_bits,
    float* out_y,
    int64_t M,
    int64_t K_u64,
    float alpha,
    float beta
) {
    #pragma omp parallel for schedule(static)
    for (int64_t m = 0; m < M; ++m) {
        const uint64_t* row = bitboard_matrix + m * K_u64;
        int64_t match_count = dot_product_bitalg_avx512(row, x_bits, K_u64);
        int64_t total_bits = K_u64 * 64;
        // Map matches to centered bipolar dot-product: 2 * matches - total_bits
        float bipolar_dot = static_cast<float>(2 * match_count - total_bits);
        out_y[m] = alpha * bipolar_dot + beta;
    }
}

} // namespace weft5
