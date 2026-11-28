#pragma once
#include <cstdint>
#include <vector>
#include <cstring>
#include <immintrin.h>

namespace weft3 {

/**
 * WEFT-3: AVX-512 VNNI Vectorized Dot Product Kernels
 * Target Architecture: Zen 4 / Zen 5 / Alder Lake / Sapphire Rapids
 * Hardware Instruction: vpdpbusd (_mm512_dpbusd_epi32)
 *
 * Computes:
 *   accum[i] += sum_{k=0..3} (uint8_t)(A[4*i + k]) * (int8_t)(B[4*i + k])
 * Each 512-bit vector operation computes 64 8-bit integer multiplications
 * and accumulates into 16 32-bit integer lanes in a single clock cycle.
 */

// Compute dot product of unsigned uint8 activations (A) and signed int8 weights (B)
inline int32_t dot_product_vnni_avx512(const uint8_t* a_u8, const int8_t* b_i8, int64_t n) {
    __m512i accum = _mm512_setzero_si512();
    int64_t i = 0;

    for (; i + 64 <= n; i += 64) {
        __m512i va = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(a_u8 + i));
        __m512i vb = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(b_i8 + i));
        accum = _mm512_dpbusd_epi32(accum, va, vb);
    }

    // Horizontal reduction of 16 int32 lanes
    int32_t buf[16];
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(buf), accum);
    int32_t total = 0;
    for (int k = 0; k < 16; ++k) {
        total += buf[k];
    }

    // Scalar tail
    for (; i < n; ++i) {
        total += static_cast<int32_t>(a_u8[i]) * static_cast<int32_t>(b_i8[i]);
    }

    return total;
}

// Batch VNNI GEMV: Matrix [M, K] (signed int8) x Vector [K] (unsigned uint8) -> [M] (float32)
inline void gemv_vnni_avx512(
    const int8_t* matrix_w,   // [M, K]
    const uint8_t* vec_x,     // [K]
    float* out_y,             // [M]
    int64_t M,
    int64_t K,
    float scale_w,
    float scale_x
) {
    const float combined_scale = scale_w * scale_x;

    #pragma omp parallel for schedule(static)
    for (int64_t m = 0; m < M; ++m) {
        const int8_t* row = matrix_w + m * K;
        int32_t dot_int = dot_product_vnni_avx512(vec_x, row, K);
        out_y[m] = static_cast<float>(dot_int) * combined_scale;
    }
}

// In-register INT4 Nibble Unpack & VNNI Dot Product
// Packed INT4: 2 nibbles per byte. Unpacks 32 bytes (64 nibbles) into 64 uint8 activations
inline int32_t dot_product_int4_vnni_avx512(
    const uint8_t* packed_w_int4, // K/2 bytes
    const uint8_t* act_u8,        // K bytes
    int64_t K
) {
    __m512i accum = _mm512_setzero_si512();
    const __m512i low_mask = _mm512_set1_epi8(0x0F);
    int64_t i = 0;

    // Process 64 input tokens per iteration (32 bytes packed)
    for (; i + 64 <= K; i += 64) {
        // Load 32 bytes (64 nibbles)
        __m256i packed_half = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(packed_w_int4 + i / 2));
        
        // Broadcast / unpack into 512-bit register: low nibbles and high nibbles
        // We unpack 32 bytes into 64 bytes using byte interleave
        __m512i packed_512 = _mm512_cvtepu8_epi16(packed_half); // Each 16-bit word has 1 byte
        __m512i low_nibbles = _mm512_and_si512(packed_512, low_mask);
        __m512i high_nibbles = _mm512_and_si512(_mm512_srli_epi16(packed_512, 4), low_mask);

        // Pack back to 64 bytes
        __m512i unpacked_weights = _mm512_packus_epi16(low_nibbles, high_nibbles);

        // Load 64 uint8 activations
        __m512i va = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(act_u8 + i));

        // Single-cycle VNNI MAC
        accum = _mm512_dpbusd_epi32(accum, va, unpacked_weights);
    }

    int32_t buf[16];
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(buf), accum);
    int32_t total = 0;
    for (int k = 0; k < 16; ++k) {
        total += buf[k];
    }

    // Scalar tail
    for (; i < K; ++i) {
        uint8_t byte_val = packed_w_int4[i / 2];
        uint8_t nibble = (i % 2 == 0) ? (byte_val & 0x0F) : ((byte_val >> 4) & 0x0F);
        total += static_cast<int32_t>(act_u8[i]) * static_cast<int32_t>(nibble);
    }

    return total;
}

} // namespace weft3
