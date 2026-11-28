#pragma once
#include <cstdint>
#include <vector>
#include <cstring>
#include <immintrin.h>

namespace weft4 {

/**
 * WEFT-4: AVX-512 BF16 (bfloat16) Vectorized Dot Product & GEMV Kernels
 * Target Architecture: Zen 4 / Zen 5 / Cooper Lake / Sapphire Rapids
 * Hardware Instruction: vdpbf16ps (_mm512_dpbf16_ps)
 *
 * Computes:
 *   accum[i] += A_bf16[2*i] * B_bf16[2*i] + A_bf16[2*i + 1] * B_bf16[2*i + 1]
 * Each 512-bit vector operation consumes 32 BF16 pairs (64 BF16 numbers)
 * and accumulates into 16 32-bit float lanes in a single clock cycle.
 */

// Compute dot product of two BF16 vectors stored as uint16_t arrays
inline float dot_product_bf16_avx512(const uint16_t* a_bf16, const uint16_t* b_bf16, int64_t n) {
    __m512 accum = _mm512_setzero_ps();
    int64_t i = 0;

    // Process 32 pairs (64 BF16 elements) per iteration
    for (; i + 32 <= n; i += 32) {
        // Load 32 x 16-bit elements = 512 bits
        __m512bh va = reinterpret_cast<__m512bh>(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(a_bf16 + i)));
        __m512bh vb = reinterpret_cast<__m512bh>(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(b_bf16 + i)));
        accum = _mm512_dpbf16_ps(accum, va, vb);
    }

    // Horizontal reduction of 16 float lanes
    float buf[16];
    _mm512_storeu_ps(buf, accum);
    float total = 0.0f;
    for (int k = 0; k < 16; ++k) {
        total += buf[k];
    }

    // Scalar tail conversion
    for (; i < n; ++i) {
        uint32_t a32 = static_cast<uint32_t>(a_bf16[i]) << 16;
        uint32_t b32 = static_cast<uint32_t>(b_bf16[i]) << 16;
        float fa, fb;
        std::memcpy(&fa, &a32, sizeof(float));
        std::memcpy(&fb, &b32, sizeof(float));
        total += fa * fb;
    }

    return total;
}

// Batch BF16 GEMV: Matrix [M, K] (BF16) x Vector [K] (BF16) -> [M] (float32)
inline void gemv_bf16_avx512(
    const uint16_t* matrix_w, // [M, K] in BF16
    const uint16_t* vec_x,    // [K] in BF16
    float* out_y,             // [M] in FP32
    int64_t M,
    int64_t K
) {
    #pragma omp parallel for schedule(static)
    for (int64_t m = 0; m < M; ++m) {
        const uint16_t* row = matrix_w + m * K;
        out_y[m] = dot_product_bf16_avx512(row, vec_x, K);
    }
}

} // namespace weft4
