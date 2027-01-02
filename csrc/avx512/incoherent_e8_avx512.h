#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace weft {

// In-place normalized Walsh-Hadamard Transform on blocks of size block_dim (power of 2).
inline void fwht_blocks_f32(float* buf, int n, int block_dim) {
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(block_dim));
    const int num_blocks = n / block_dim;
    for (int b = 0; b < num_blocks; ++b) {
        float* blk = buf + static_cast<size_t>(b) * block_dim;
        for (int len = 1; len < block_dim; len <<= 1) {
            for (int i = 0; i < block_dim; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    float u = blk[i + j];
                    float v = blk[i + j + len];
                    blk[i + j] = u + v;
                    blk[i + j + len] = u - v;
                }
            }
        }
        for (int i = 0; i < block_dim; ++i) {
            blk[i] *= inv_sqrt;
        }
    }
}

// Incoherent E8 GEMV:
// 1. x_rot = FWHT(x * signs_in)
// 2. y[r] = scale_h[r] * sum_b block_scale[r, b] * sum_{k=0}^7 e8_points[r, b, k] * (x_rot[b*8+k] * scale_g[b*8+k]) + bias[r]
inline void incoherent_e8_gemv_f32(
    const float* x,
    const float* signs_in,
    int block_dim,
    const float* e8_points,
    const float* block_scale,
    const float* scale_h,
    const float* scale_g,
    const float* bias,
    float* y,
    int out_features,
    int in_features,
    const float* smooth_scales = nullptr
) {
    std::vector<float> x_rot(in_features);
    for (int i = 0; i < in_features; ++i) {
        float xi = (smooth_scales != nullptr) ? (x[i] / smooth_scales[i]) : x[i];
        x_rot[i] = xi * signs_in[i];
    }
    const int usable = (in_features / block_dim) * block_dim;
    if (usable > 0 && block_dim > 1) {
        fwht_blocks_f32(x_rot.data(), usable, block_dim);
    }

    const int num_blocks = (in_features + 7) / 8;
    for (int r = 0; r < out_features; ++r) {
        float row_acc = 0.0f;
        const float* row_pts = e8_points + static_cast<size_t>(r) * num_blocks * 8;
        const float* row_bs = block_scale + static_cast<size_t>(r) * num_blocks;
        for (int b = 0; b < num_blocks; ++b) {
            const int base_col = b * 8;
            const int valid = (base_col + 8 <= in_features) ? 8 : (in_features - base_col);
            const float* pt = row_pts + static_cast<size_t>(b) * 8;
            float dot = 0.0f;
#if defined(__AVX512F__)
            if (valid == 8) {
                __m256 vx = _mm256_mul_ps(_mm256_loadu_ps(x_rot.data() + base_col), _mm256_loadu_ps(scale_g + base_col));
                __m256 vp = _mm256_loadu_ps(pt);
                __m256 p8 = _mm256_mul_ps(vx, vp);
                __m128 hi = _mm256_extractf128_ps(p8, 1);
                __m128 lo = _mm256_castps256_ps128(p8);
                __m128 s4 = _mm_add_ps(lo, hi);
                s4 = _mm_hadd_ps(s4, s4);
                s4 = _mm_hadd_ps(s4, s4);
                dot = _mm_cvtss_f32(s4);
            } else
#endif
            {
                for (int k = 0; k < valid; ++k) {
                    dot += pt[k] * (x_rot[base_col + k] * scale_g[base_col + k]);
                }
            }
            row_acc += row_bs[b] * dot;
        }
        float val = row_acc * scale_h[r];
        if (bias != nullptr) {
            val += bias[r];
        }
        y[r] = val;
    }
}

inline void incoherent_e8_gemv_2shell_f32(
    const float* x,
    const float* signs_in,
    int block_dim,
    const float* pts0, const float* bs0, const float* sh0,
    const float* pts1, const float* bs1, const float* sh1,
    const float* sg,
    const float* bias,
    float* y,
    int out_features,
    int in_features,
    const float* smooth_scales = nullptr
) {
    std::vector<float> y0(out_features), y1(out_features);
    incoherent_e8_gemv_f32(x, signs_in, block_dim, pts0, bs0, sh0, sg, bias, y0.data(), out_features, in_features, smooth_scales);
    incoherent_e8_gemv_f32(x, signs_in, block_dim, pts1, bs1, sh1, sg, nullptr, y1.data(), out_features, in_features, smooth_scales);
    for (int r = 0; r < out_features; ++r) {
        y[r] = y0[r] + y1[r];
    }
}

} // namespace weft
