#pragma once
#include <cstdint>
#include <cstddef>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace weft {

// 24D Leech Lattice (Λ24) block-wise GEMV kernel:
// Computes y[row] = scale_h[row] * sum_{b=0}^{num_blocks-1} block_scale[row, b] *
//                   sum_{k=0}^{23} leech_points[row, b, k] * (x[b*24 + k] * scale_g[b*24 + k]) + bias[row]
inline void leech24_polytope_gemv_f32(
    const float* x,
    const float* leech_points,
    const float* block_scale,
    const float* scale_h,
    const float* scale_g,
    const float* bias,
    float* y,
    int out_features,
    int in_features
) {
    const int num_blocks = (in_features + 23) / 24;
    for (int r = 0; r < out_features; ++r) {
        float row_acc = 0.0f;
        const float* row_pts = leech_points + static_cast<size_t>(r) * num_blocks * 24;
        const float* row_bscale = block_scale + static_cast<size_t>(r) * num_blocks;

        for (int b = 0; b < num_blocks; ++b) {
            const int base_col = b * 24;
            const int valid = (base_col + 24 <= in_features) ? 24 : (in_features - base_col);
            const float* pt = row_pts + static_cast<size_t>(b) * 24;
            float block_dot = 0.0f;

#if defined(__AVX512F__)
            if (valid == 24) {
                __m512 vx0 = _mm512_mul_ps(_mm512_loadu_ps(x + base_col), _mm512_loadu_ps(scale_g + base_col));
                __m512 vp0 = _mm512_loadu_ps(pt);
                __m512 acc16 = _mm512_mul_ps(vx0, vp0);
                block_dot = _mm512_reduce_add_ps(acc16);

                __m256 vx1 = _mm256_mul_ps(_mm256_loadu_ps(x + base_col + 16), _mm256_loadu_ps(scale_g + base_col + 16));
                __m256 vp1 = _mm256_loadu_ps(pt + 16);
                __m256 p8 = _mm256_mul_ps(vx1, vp1);
                __m128 hi = _mm256_extractf128_ps(p8, 1);
                __m128 lo = _mm256_castps256_ps128(p8);
                __m128 s4 = _mm_add_ps(lo, hi);
                s4 = _mm_hadd_ps(s4, s4);
                s4 = _mm_hadd_ps(s4, s4);
                block_dot += _mm_cvtss_f32(s4);
            } else
#endif
            {
                for (int k = 0; k < valid; ++k) {
                    block_dot += pt[k] * (x[base_col + k] * scale_g[base_col + k]);
                }
            }
            row_acc += row_bscale[b] * block_dot;
        }
        float val = row_acc * scale_h[r];
        if (bias != nullptr) {
            val += bias[r];
        }
        y[r] = val;
    }
}

} // namespace weft
