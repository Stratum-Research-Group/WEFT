#pragma once
#include <cstdint>
#include <cstring>
#include <immintrin.h>

extern "C" {

static inline void e8_1bpw_gemv_f32_c(
    const float* x,
    const uint8_t* root_idx,
    const uint8_t* bs_u8,
    const float* super_scale,
    const float* scale_h,
    const float* scale_g,
    const float* codebook_f32,
    const float* bias,
    float* out,
    int out_features,
    int in_features,
    int num_blocks,
    int ng
) {
    for (int r = 0; r < out_features; ++r) {
        float acc = 0.0f;
        const uint8_t* r_row = root_idx + (size_t)r * num_blocks;
        const uint8_t* bs_row = bs_u8 + (size_t)r * num_blocks;
        const float* ss_row = super_scale + (size_t)r * ng;

        for (int b = 0; b < num_blocks; ++b) {
            const float* cb = codebook_f32 + (size_t)r_row[b] * 8;
            const float sc = ((float)bs_row[b] / 255.0f) * ss_row[b / 8];
            const int k0 = b * 8;
            if (k0 + 8 <= in_features) {
#if defined(__AVX512F__) || defined(__AVX2__)
                __m256 vx = _mm256_loadu_ps(x + k0);
                __m256 vsg = _mm256_loadu_ps(scale_g + k0);
                __m256 vcb = _mm256_loadu_ps(cb);
                __m256 vprod = _mm256_mul_ps(_mm256_mul_ps(vx, vsg), vcb);
                __m128 lo = _mm256_castps256_ps128(vprod);
                __m128 hi = _mm256_extractf128_ps(vprod, 1);
                __m128 s = _mm_add_ps(lo, hi);
                s = _mm_hadd_ps(s, s);
                s = _mm_hadd_ps(s, s);
                acc += _mm_cvtss_f32(s) * sc;
#else
                float blk_sum = 0.0f;
                for (int c = 0; c < 8; ++c) {
                    blk_sum += x[k0 + c] * scale_g[k0 + c] * cb[c];
                }
                acc += blk_sum * sc;
#endif
            } else {
                float blk_sum = 0.0f;
                for (int c = 0; c < 8 && (k0 + c) < in_features; ++c) {
                    blk_sum += x[k0 + c] * scale_g[k0 + c] * cb[c];
                }
                acc += blk_sum * sc;
            }
        }
        float y = acc * scale_h[r];
        if (bias != nullptr) {
            y += bias[r];
        }
        out[r] = y;
    }
}

}  // extern "C"
