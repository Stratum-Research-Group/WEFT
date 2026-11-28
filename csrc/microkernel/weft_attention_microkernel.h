#pragma once
#include <cstdint>
#include <cstddef>
#include <cmath>
#include <vector>
#include <algorithm>
#include <immintrin.h>

namespace weft {
namespace microkernel {

/**
 * Microkernel 5: Causal Fused Flash-Attention with In-Register Online Softmax (AVX-512)
 * Computes:
 *   O = Softmax(Q . K^T / sqrt(d)) . V
 * using the Milakov-Gimelshein running maximum algorithm directly in CPU L1/L2 cache.
 * Eliminates the O(N^2) quadratic memory allocation footprint of standard attention.
 */
inline void fused_flash_attention_avx512(
    const float* __restrict__ Q,  // [num_heads, head_dim]
    const float* __restrict__ K,  // [seq_len, head_dim]
    const float* __restrict__ V,  // [seq_len, head_dim]
    float* __restrict__ O,        // [num_heads, head_dim]
    size_t seq_len,
    size_t head_dim = 64
) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const __m512 v_scale = _mm512_set1_ps(scale);

    // Accumulators for online softmax: m_i (running max), l_i (running sum of exp)
    float m_prev = -1e30f;
    float l_prev = 0.0f;

    alignas(64) float acc_o[64];
    for (size_t d = 0; d < head_dim; ++d) acc_o[d] = 0.0f;

    // Stream across all past key-value tokens in sequence
    for (size_t t = 0; t < seq_len; ++t) {
        const float* k_t = K + t * head_dim;
        const float* v_t = V + t * head_dim;

        // 1. In-register Dot product S_t = (Q . K_t) * scale
        __m512 v_dot = _mm512_setzero_ps();
        for (size_t d = 0; d < head_dim; d += 16) {
            __m512 vq = _mm512_loadu_ps(Q + d);
            __m512 vk = _mm512_loadu_ps(k_t + d);
            v_dot = _mm512_fmadd_ps(vq, vk, v_dot);
        }
        float s_t = _mm512_reduce_add_ps(v_dot) * scale;

        // 2. Online Softmax update
        float m_curr = std::max(m_prev, s_t);
        float alpha = std::exp(m_prev - m_curr);
        float p_t = std::exp(s_t - m_curr);
        float l_curr = l_prev * alpha + p_t;

        // 3. Rescale previous output accumulator and accumulate P_t * V_t
        __m512 v_alpha = _mm512_set1_ps(alpha);
        __m512 v_pt = _mm512_set1_ps(p_t);

        for (size_t d = 0; d < head_dim; d += 16) {
            __m512 vo = _mm512_loadu_ps(acc_o + d);
            __m512 vv = _mm512_loadu_ps(v_t + d);
            // acc_o = acc_o * alpha + p_t * v_t
            vo = _mm512_fmadd_ps(vv, v_pt, _mm512_mul_ps(vo, v_alpha));
            _mm512_storeu_ps(acc_o + d, vo);
        }

        m_prev = m_curr;
        l_prev = l_curr;
    }

    // 4. Final normalization: O = acc_o / l_prev
    float inv_l = 1.0f / (l_prev + 1e-8f);
    __m512 v_inv_l = _mm512_set1_ps(inv_l);
    for (size_t d = 0; d < head_dim; d += 16) {
        __m512 vo = _mm512_loadu_ps(acc_o + d);
        _mm512_storeu_ps(O + d, _mm512_mul_ps(vo, v_inv_l));
    }
}

} // namespace microkernel
} // namespace weft
