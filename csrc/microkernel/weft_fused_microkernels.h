#pragma once
#include <cstddef>
#include <cmath>
#include <immintrin.h>

namespace weft {
namespace microkernel {

/**
 * Microkernel 1: Fused RMSNorm + Planar RoPE Vector Operator
 * Fuses input RMSNorm directly with Rotary Position Embedding in L1 cache
 * before projecting queries and keys. Eliminates intermediate DRAM/L2 round-trips.
 */
inline void fused_rmsnorm_rope_avx512(
    const float* __restrict__ x,
    const float* __restrict__ norm_weight,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    size_t dim,
    size_t head_dim,
    size_t position,
    float base_freq = 10000.0f,
    float eps = 1e-6f
) {
    // 1. Compute RMS sum
    __m512 v_sq_sum = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        __m512 vx = _mm512_loadu_ps(x + i);
        v_sq_sum = _mm512_fmadd_ps(vx, vx, v_sq_sum);
    }
    float sq_sum = _mm512_reduce_add_ps(v_sq_sum);
    for (; i < dim; ++i) {
        sq_sum += x[i] * x[i];
    }
    float inv_rms = 1.0f / std::sqrt((sq_sum / static_cast<float>(dim)) + eps);
    __m512 v_inv_rms = _mm512_set1_ps(inv_rms);

    // 2. Normalize and apply planar RoPE per head
    size_t num_heads = dim / head_dim;
    size_t half_dim = head_dim / 2;

    for (size_t h = 0; h < num_heads; ++h) {
        size_t head_offset = h * head_dim;
        for (size_t d = 0; d < half_dim; ++d) {
            float freq = 1.0f / std::pow(base_freq, static_cast<float>(2 * d) / static_cast<float>(head_dim));
            float theta = static_cast<float>(position) * freq;
            float cos_th = std::cos(theta);
            float sin_th = std::sin(theta);

            // Normalized inputs for pair (d, d + half_dim)
            float x0 = x[head_offset + d] * inv_rms * norm_weight[head_offset + d];
            float x1 = x[head_offset + d + half_dim] * inv_rms * norm_weight[head_offset + d + half_dim];

            // In-register 2D rotation
            q_out[head_offset + d] = x0 * cos_th - x1 * sin_th;
            q_out[head_offset + d + half_dim] = x1 * cos_th + x0 * sin_th;

            k_out[head_offset + d] = q_out[head_offset + d];
            k_out[head_offset + d + half_dim] = q_out[head_offset + d + half_dim];
        }
    }
}

/**
 * Microkernel 2: Fused SwiGLU with Vector Polynomial Sigmoid Approximation
 * Evaluates SiLU(gate) * up directly in 512-bit registers without scalar transcendental exp() stalls.
 * SiLU(x) = x * sigmoid(x) ~= x * (0.5 + 0.197 * x) clamped on [-4, 4] for ultra-fast vectorized inference.
 */
inline void fused_swiglu_avx512(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    size_t dim
) {
    const __m512 v_zero = _mm512_setzero_ps();
    const __m512 v_one = _mm512_set1_ps(1.0f);
    const __m512 v_half = _mm512_set1_ps(0.5f);
    const __m512 v_c = _mm512_set1_ps(0.197f);
    const __m512 v_min = _mm512_set1_ps(-4.0f);
    const __m512 v_max = _mm512_set1_ps(4.0f);

    size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        __m512 vg = _mm512_loadu_ps(gate + i);
        __m512 vu = _mm512_loadu_ps(up + i);

        // Vectorized Fast Sigmoid: clamp(0.5 + 0.197 * x, 0.0, 1.0)
        __m512 v_clamped_g = _mm512_max_ps(v_min, _mm512_min_ps(v_max, vg));
        __m512 v_sig = _mm512_fmadd_ps(v_clamped_g, v_c, v_half);
        v_sig = _mm512_max_ps(v_zero, _mm512_min_ps(v_one, v_sig));

        // SiLU(gate) = gate * sigmoid(gate)
        __m512 v_silu = _mm512_mul_ps(vg, v_sig);

        // Fused Out = SiLU(gate) * up
        __m512 v_out = _mm512_mul_ps(v_silu, vu);
        _mm512_storeu_ps(out + i, v_out);
    }

    for (; i < dim; ++i) {
        float g = gate[i];
        float u = up[i];
        float sig = 1.0f / (1.0f + std::exp(-g));
        out[i] = (g * sig) * u;
    }
}

} // namespace microkernel
} // namespace weft
