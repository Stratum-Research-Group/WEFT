#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace weft {

inline float fp16_bits_to_f32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

inline void nearest_d8_f32(const float* x8, float* q8) {
    int64_t sum = 0;
    int worst = 0;
    float worst_diff = -1.0f;
    for (int i = 0; i < 8; ++i) {
        float qi = std::nearbyint(x8[i]);
        // Match Python torch.round (round-to-even is default for nearbyint under FE_TONEAREST)
        q8[i] = qi;
        sum += static_cast<int64_t>(qi);
        float d = std::fabs(x8[i] - qi);
        if (d > worst_diff) {
            worst_diff = d;
            worst = i;
        }
    }
    if ((sum & 1) != 0) {
        q8[worst] += (x8[worst] >= q8[worst]) ? 1.0f : -1.0f;
    }
}

inline void nearest_e8_f32(const float* x8, float* q8) {
    float a[8], b[8], shifted[8];
    nearest_d8_f32(x8, a);
    for (int i = 0; i < 8; ++i) shifted[i] = x8[i] - 0.5f;
    nearest_d8_f32(shifted, b);
    for (int i = 0; i < 8; ++i) b[i] += 0.5f;

    float da = 0.0f, db = 0.0f;
    for (int i = 0; i < 8; ++i) {
        float ea = x8[i] - a[i];
        float eb = x8[i] - b[i];
        da += ea * ea;
        db += eb * eb;
    }
    const float* best = (da <= db) ? a : b;
    for (int i = 0; i < 8; ++i) q8[i] = best[i];
}

/**
 * Evaluates E8PolytopeLinear forward pass:
 *   y[o] = scale_h[o] * sum_{b=0..num_blocks-1} (block_scale[o, b] * sum_{k=0..7} 0.5*q_int8[o,b,k] * (x * scale_g)[8b+k]) + bias[o]
 * Processes 16 lanes (2 x 8D E8 blocks) per ZMM register when AVX-512F is enabled.
 */
inline void e8_polytope_linear_forward(
    const int8_t* q_int8,        // [d_out, num_blocks, 8] lossless 2*e8 coordinates
    const float* block_scale,    // [d_out, num_blocks]
    const float* scale_h,        // [d_out]
    const float* scale_g,        // [d_in]
    const float* x_in,           // [d_in]
    const float* bias_opt,       // [d_out] or nullptr
    int64_t d_out,
    int64_t d_in,
    int64_t num_blocks,
    float* y_out
) {
    const int64_t padded_in = num_blocks * 8;
    std::vector<float> x_scaled(static_cast<size_t>(padded_in), 0.0f);
    for (int64_t i = 0; i < d_in; ++i) {
        x_scaled[i] = x_in[i] * scale_g[i];
    }

#if defined(__AVX512F__)
    const int64_t d_even = (d_out / 2) * 2;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (d_out * num_blocks >= 4096)
#endif
    for (int64_t o = 0; o < d_even; o += 2) {
        const int8_t* q_row0 = q_int8 + o * padded_in;
        const int8_t* q_row1 = q_row0 + padded_in;
        const float* bs_row0 = block_scale + o * num_blocks;
        const float* bs_row1 = bs_row0 + num_blocks;
        int64_t b = 0;
        __m512 vacc0 = _mm512_setzero_ps();
        __m512 vacc1 = _mm512_setzero_ps();
        const __m512 half = _mm512_set1_ps(0.5f);
        for (; b + 2 <= num_blocks; b += 2) {
            __m512 xv = _mm512_loadu_ps(x_scaled.data() + b * 8);
            __m512 qf0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q_row0 + b * 8)))), half);
            __m512 qf1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q_row1 + b * 8)))), half);
            __m512 vb0 = _mm512_mask_blend_ps(0xFF00u, _mm512_set1_ps(bs_row0[b]), _mm512_set1_ps(bs_row0[b + 1]));
            __m512 vb1 = _mm512_mask_blend_ps(0xFF00u, _mm512_set1_ps(bs_row1[b]), _mm512_set1_ps(bs_row1[b + 1]));
            vacc0 = _mm512_fmadd_ps(_mm512_mul_ps(qf0, vb0), xv, vacc0);
            vacc1 = _mm512_fmadd_ps(_mm512_mul_ps(qf1, vb1), xv, vacc1);
        }
        float row_acc0 = _mm512_reduce_add_ps(vacc0);
        float row_acc1 = _mm512_reduce_add_ps(vacc1);
        for (; b < num_blocks; ++b) {
            float bsum0 = 0.0f, bsum1 = 0.0f;
            for (int k = 0; k < 8; ++k) {
                float xk = x_scaled[b * 8 + k];
                bsum0 += 0.5f * static_cast<float>(q_row0[b * 8 + k]) * xk;
                bsum1 += 0.5f * static_cast<float>(q_row1[b * 8 + k]) * xk;
            }
            row_acc0 += bsum0 * bs_row0[b];
            row_acc1 += bsum1 * bs_row1[b];
        }
        float val0 = row_acc0 * scale_h[o];
        float val1 = row_acc1 * scale_h[o + 1];
        if (bias_opt) { val0 += bias_opt[o]; val1 += bias_opt[o + 1]; }
        y_out[o] = val0;
        y_out[o + 1] = val1;
    }
    if (d_even < d_out) {
        int64_t o = d_even;
        const int8_t* q_row = q_int8 + o * padded_in;
        const float* bs_row = block_scale + o * num_blocks;
        int64_t b = 0;
        __m512 vacc = _mm512_setzero_ps();
        const __m512 half = _mm512_set1_ps(0.5f);
        for (; b + 2 <= num_blocks; b += 2) {
            __m512 xv = _mm512_loadu_ps(x_scaled.data() + b * 8);
            __m512 qf = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q_row + b * 8)))), half);
            __m512 vb = _mm512_mask_blend_ps(0xFF00u, _mm512_set1_ps(bs_row[b]), _mm512_set1_ps(bs_row[b + 1]));
            vacc = _mm512_fmadd_ps(_mm512_mul_ps(qf, vb), xv, vacc);
        }
        float row_acc = _mm512_reduce_add_ps(vacc);
        for (; b < num_blocks; ++b) {
            float bsum = 0.0f;
            for (int k = 0; k < 8; ++k) bsum += 0.5f * static_cast<float>(q_row[b * 8 + k]) * x_scaled[b * 8 + k];
            row_acc += bsum * bs_row[b];
        }
        float val = row_acc * scale_h[o];
        if (bias_opt) val += bias_opt[o];
        y_out[o] = val;
    }
#else
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (d_out * num_blocks >= 4096)
#endif
    for (int64_t o = 0; o < d_out; ++o) {
        const int8_t* q_row = q_int8 + o * padded_in;
        const float* bs_row = block_scale + o * num_blocks;
        float row_acc = 0.0f;
        for (int64_t b = 0; b < num_blocks; ++b) {
            float bsum = 0.0f;
            for (int k = 0; k < 8; ++k) {
                bsum += 0.5f * static_cast<float>(q_row[b * 8 + k]) * x_scaled[b * 8 + k];
            }
            row_acc += bsum * bs_row[b];
        }
        float val = row_acc * scale_h[o];
        if (bias_opt) val += bias_opt[o];
        y_out[o] = val;
    }
#endif
}

/**
 * Evaluates packed 4-bit nibble E8PolytopeLinear forward pass without expanding to int8:
 *   q_packed4: [d_out, num_blocks * 4] (low nibble = even weight, high nibble = odd weight, signed 4-bit)
 *   x_scaled:  [num_blocks * 8] pre-scaled by scale_g and zero-padded to num_blocks * 8
 */
inline void e8_polytope_packed4_forward(
    const uint8_t* q_packed4,
    const float* block_scale,
    const float* scale_h,
    const float* x_scaled,
    const float* bias_opt,
    int64_t d_out,
    int64_t d_in,
    int64_t num_blocks,
    float* y_out
) {
    (void)d_in;
    const int64_t row_bytes = num_blocks * 4;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (d_out * num_blocks >= 4096)
#endif
    for (int64_t o = 0; o < d_out; ++o) {
        const uint8_t* p_row = q_packed4 + o * row_bytes;
        const float* bs_row = block_scale + o * num_blocks;
        float row_acc = 0.0f;

#if defined(__AVX512F__)
        int64_t b = 0;
        __m512 vacc = _mm512_setzero_ps();
        const __m512 half = _mm512_set1_ps(0.5f);
        const __m512i mask_lo = _mm512_set1_epi32(0x0F);
        const __m512i shift_perm = _mm512_set_epi32(
            15, 15, 14, 14, 13, 13, 12, 12, 11, 11, 10, 10, 9, 9, 8, 8
        );
        (void)shift_perm;
        for (; b + 2 <= num_blocks; b += 2) {
            uint64_t p8 = 0;
            std::memcpy(&p8, p_row + b * 4, 8);
            __m128i bytes8 = _mm_cvtsi64_si128(static_cast<long long>(p8));
            __m128i lo_nib = _mm_and_si128(bytes8, _mm_set1_epi8(0x0F));
            __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(bytes8, 4), _mm_set1_epi8(0x0F));
            __m128i interleaved = _mm_unpacklo_epi8(lo_nib, hi_nib);  // 16 signed-4bit nibbles in low 4 bits
            __m512i qi32 = _mm512_srai_epi32(_mm512_slli_epi32(_mm512_cvtepu8_epi32(interleaved), 28), 28);
            (void)mask_lo;
            __m512 qf = _mm512_mul_ps(_mm512_cvtepi32_ps(qi32), half);
            __m512 xv = _mm512_loadu_ps(x_scaled + b * 8);
            __m512 vb = _mm512_mask_blend_ps(0xFF00u, _mm512_set1_ps(bs_row[b]), _mm512_set1_ps(bs_row[b + 1]));
            vacc = _mm512_fmadd_ps(_mm512_mul_ps(qf, vb), xv, vacc);
        }
        row_acc = _mm512_reduce_add_ps(vacc);
        for (; b < num_blocks; ++b) {
            float bsum = 0.0f;
            for (int i = 0; i < 4; ++i) {
                uint8_t byte_v = p_row[b * 4 + i];
                int8_t lo = static_cast<int8_t>(byte_v & 0x0Fu); if (lo >= 8) lo -= 16;
                int8_t hi = static_cast<int8_t>((byte_v >> 4) & 0x0Fu); if (hi >= 8) hi -= 16;
                bsum += 0.5f * static_cast<float>(lo) * x_scaled[b * 8 + 2 * i];
                bsum += 0.5f * static_cast<float>(hi) * x_scaled[b * 8 + 2 * i + 1];
            }
            row_acc += bsum * bs_row[b];
        }
#else
        for (int64_t b = 0; b < num_blocks; ++b) {
            float bsum = 0.0f;
            for (int i = 0; i < 4; ++i) {
                uint8_t byte_v = p_row[b * 4 + i];
                int8_t lo = static_cast<int8_t>(byte_v & 0x0Fu); if (lo >= 8) lo -= 16;
                int8_t hi = static_cast<int8_t>((byte_v >> 4) & 0x0Fu); if (hi >= 8) hi -= 16;
                bsum += 0.5f * static_cast<float>(lo) * x_scaled[b * 8 + 2 * i];
                bsum += 0.5f * static_cast<float>(hi) * x_scaled[b * 8 + 2 * i + 1];
            }
            row_acc += bsum * bs_row[b];
        }
#endif
        float val = row_acc * scale_h[o];
        if (bias_opt) val += bias_opt[o];
        y_out[o] = val;
    }
}

/**
 * Evaluates packed 4-bit nibble E8PolytopeLinear / Leech24PolytopeLinear forward pass
 * with inline u8/u4 superblock scale decoding (zero intermediate row_bs allocation).
 *   scale_mode: 0=fp32 block_scale, 1=E8 u8, 2=E8 u4, 3=Leech24 u8, 4=Leech24 u4
 */
template <int SCALE_MODE>
inline void e8_polytope_packed4_scaled_forward_impl(
    const uint8_t* q_packed4,
    const float* block_scale,
    const uint8_t* bs_packed,
    const float* super_scale,
    const float* scale_h,
    const float* x_scaled,
    const float* bias_opt,
    int64_t d_out,
    int64_t d_in,
    int64_t num_blocks,
    float* y_out
) {
    (void)d_in;
    const int64_t row_bytes = num_blocks * 4;
    const int64_t nb24 = num_blocks / 3;
    const int64_t ng = (SCALE_MODE >= 3) ? ((nb24 + 7) / 8) : ((num_blocks + 7) / 8);
    const int64_t bs_cols = (SCALE_MODE == 1) ? num_blocks
        : (SCALE_MODE == 2) ? ((num_blocks + 1) / 2)
        : (SCALE_MODE == 3) ? nb24
        : (SCALE_MODE == 4) ? ((nb24 + 1) / 2) : 0;

    auto get_bs = [&](int64_t o, int64_t b) -> float {
        if constexpr (SCALE_MODE == 0) {
            return block_scale[o * num_blocks + b];
        } else if constexpr (SCALE_MODE == 1) {
            return (static_cast<float>(bs_packed[o * bs_cols + b]) / 255.0f) * super_scale[o * ng + (b / 8)];
        } else if constexpr (SCALE_MODE == 2) {
            uint8_t bv = bs_packed[o * bs_cols + (b / 2)];
            return (static_cast<float>((bv >> ((b & 1) * 4)) & 0xF) / 15.0f) * super_scale[o * ng + (b / 8)];
        } else if constexpr (SCALE_MODE == 3) {
            int64_t b24 = b / 3;
            return (static_cast<float>(bs_packed[o * bs_cols + b24]) / 255.0f) * super_scale[o * ng + (b24 / 8)];
        } else {
            int64_t b24 = b / 3;
            uint8_t bv = bs_packed[o * bs_cols + (b24 / 2)];
            return (static_cast<float>((bv >> ((b24 & 1) * 4)) & 0xF) / 15.0f) * super_scale[o * ng + (b24 / 8)];
        }
    };

#if defined(__AVX512F__)
    auto decode_pair_f32 = [](const uint8_t* p, __m512 half) -> __m512 {
        uint64_t p8 = 0;
        std::memcpy(&p8, p, 8);
        __m128i bytes8 = _mm_cvtsi64_si128(static_cast<long long>(p8));
        __m128i lo_nib = _mm_and_si128(bytes8, _mm_set1_epi8(0x0F));
        __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(bytes8, 4), _mm_set1_epi8(0x0F));
        __m128i interleaved = _mm_unpacklo_epi8(lo_nib, hi_nib);
        __m512i qi32 = _mm512_srai_epi32(_mm512_slli_epi32(_mm512_cvtepu8_epi32(interleaved), 28), 28);
        return _mm512_mul_ps(_mm512_cvtepi32_ps(qi32), half);
    };
    const int64_t d_even = (d_out / 2) * 2;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (d_out * num_blocks >= 4096)
#endif
    for (int64_t o = 0; o < d_even; o += 2) {
        const uint8_t* p_row0 = q_packed4 + o * row_bytes;
        const uint8_t* p_row1 = p_row0 + row_bytes;
        int64_t b = 0;
        __m512 vacc0 = _mm512_setzero_ps();
        __m512 vacc1 = _mm512_setzero_ps();
        const __m512 half = _mm512_set1_ps(0.5f);
        for (; b + 2 <= num_blocks; b += 2) {
            __m512 xv = _mm512_loadu_ps(x_scaled + b * 8);
            __m512 qf0 = decode_pair_f32(p_row0 + b * 4, half);
            __m512 qf1 = decode_pair_f32(p_row1 + b * 4, half);
            __m512 vb0 = _mm512_mask_blend_ps(0xFF00u, _mm512_set1_ps(get_bs(o, b)), _mm512_set1_ps(get_bs(o, b + 1)));
            __m512 vb1 = _mm512_mask_blend_ps(0xFF00u, _mm512_set1_ps(get_bs(o + 1, b)), _mm512_set1_ps(get_bs(o + 1, b + 1)));
            vacc0 = _mm512_fmadd_ps(_mm512_mul_ps(qf0, vb0), xv, vacc0);
            vacc1 = _mm512_fmadd_ps(_mm512_mul_ps(qf1, vb1), xv, vacc1);
        }
        float row_acc0 = _mm512_reduce_add_ps(vacc0);
        float row_acc1 = _mm512_reduce_add_ps(vacc1);
        for (; b < num_blocks; ++b) {
            float bsum0 = 0.0f;
            float bsum1 = 0.0f;
            for (int i = 0; i < 4; ++i) {
                uint8_t b0 = p_row0[b * 4 + i];
                uint8_t b1 = p_row1[b * 4 + i];
                int8_t lo0 = static_cast<int8_t>(b0 & 0x0Fu); if (lo0 >= 8) lo0 -= 16;
                int8_t hi0 = static_cast<int8_t>((b0 >> 4) & 0x0Fu); if (hi0 >= 8) hi0 -= 16;
                int8_t lo1 = static_cast<int8_t>(b1 & 0x0Fu); if (lo1 >= 8) lo1 -= 16;
                int8_t hi1 = static_cast<int8_t>((b1 >> 4) & 0x0Fu); if (hi1 >= 8) hi1 -= 16;
                float x0 = x_scaled[b * 8 + 2 * i];
                float x1 = x_scaled[b * 8 + 2 * i + 1];
                bsum0 += 0.5f * (static_cast<float>(lo0) * x0 + static_cast<float>(hi0) * x1);
                bsum1 += 0.5f * (static_cast<float>(lo1) * x0 + static_cast<float>(hi1) * x1);
            }
            row_acc0 += bsum0 * get_bs(o, b);
            row_acc1 += bsum1 * get_bs(o + 1, b);
        }
        float val0 = row_acc0 * scale_h[o];
        float val1 = row_acc1 * scale_h[o + 1];
        if (bias_opt) {
            val0 += bias_opt[o];
            val1 += bias_opt[o + 1];
        }
        y_out[o] = val0;
        y_out[o + 1] = val1;
    }
    if (d_even < d_out) {
        int64_t o = d_even;
        const uint8_t* p_row = q_packed4 + o * row_bytes;
        int64_t b = 0;
        __m512 vacc = _mm512_setzero_ps();
        const __m512 half = _mm512_set1_ps(0.5f);
        for (; b + 2 <= num_blocks; b += 2) {
            __m512 xv = _mm512_loadu_ps(x_scaled + b * 8);
            __m512 qf = decode_pair_f32(p_row + b * 4, half);
            __m512 vb = _mm512_mask_blend_ps(0xFF00u, _mm512_set1_ps(get_bs(o, b)), _mm512_set1_ps(get_bs(o, b + 1)));
            vacc = _mm512_fmadd_ps(_mm512_mul_ps(qf, vb), xv, vacc);
        }
        float row_acc = _mm512_reduce_add_ps(vacc);
        for (; b < num_blocks; ++b) {
            float bsum = 0.0f;
            for (int i = 0; i < 4; ++i) {
                uint8_t byte_v = p_row[b * 4 + i];
                int8_t lo = static_cast<int8_t>(byte_v & 0x0Fu); if (lo >= 8) lo -= 16;
                int8_t hi = static_cast<int8_t>((byte_v >> 4) & 0x0Fu); if (hi >= 8) hi -= 16;
                bsum += 0.5f * static_cast<float>(lo) * x_scaled[b * 8 + 2 * i];
                bsum += 0.5f * static_cast<float>(hi) * x_scaled[b * 8 + 2 * i + 1];
            }
            row_acc += bsum * get_bs(o, b);
        }
        float val = row_acc * scale_h[o];
        if (bias_opt) val += bias_opt[o];
        y_out[o] = val;
    }
#else
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (d_out * num_blocks >= 4096)
#endif
    for (int64_t o = 0; o < d_out; ++o) {
        const uint8_t* p_row = q_packed4 + o * row_bytes;
        float row_acc = 0.0f;
        for (int64_t b = 0; b < num_blocks; ++b) {
            float bsum = 0.0f;
            for (int i = 0; i < 4; ++i) {
                uint8_t byte_v = p_row[b * 4 + i];
                int8_t lo = static_cast<int8_t>(byte_v & 0x0Fu); if (lo >= 8) lo -= 16;
                int8_t hi = static_cast<int8_t>((byte_v >> 4) & 0x0Fu); if (hi >= 8) hi -= 16;
                bsum += 0.5f * static_cast<float>(lo) * x_scaled[b * 8 + 2 * i];
                bsum += 0.5f * static_cast<float>(hi) * x_scaled[b * 8 + 2 * i + 1];
            }
            row_acc += bsum * get_bs(o, b);
        }
        float val = row_acc * scale_h[o];
        if (bias_opt) val += bias_opt[o];
        y_out[o] = val;
    }
#endif
}

inline void e8_polytope_packed4_scaled_forward(
    const uint8_t* q_packed4,
    const float* block_scale,
    const uint8_t* bs_packed,
    const float* super_scale,
    int scale_mode,
    const float* scale_h,
    const float* x_scaled,
    const float* bias_opt,
    int64_t d_out,
    int64_t d_in,
    int64_t num_blocks,
    float* y_out
) {
    switch (scale_mode) {
        case 0:
            e8_polytope_packed4_scaled_forward_impl<0>(q_packed4, block_scale, bs_packed, super_scale, scale_h, x_scaled, bias_opt, d_out, d_in, num_blocks, y_out);
            break;
        case 1:
            e8_polytope_packed4_scaled_forward_impl<1>(q_packed4, block_scale, bs_packed, super_scale, scale_h, x_scaled, bias_opt, d_out, d_in, num_blocks, y_out);
            break;
        case 2:
            e8_polytope_packed4_scaled_forward_impl<2>(q_packed4, block_scale, bs_packed, super_scale, scale_h, x_scaled, bias_opt, d_out, d_in, num_blocks, y_out);
            break;
        case 3:
            e8_polytope_packed4_scaled_forward_impl<3>(q_packed4, block_scale, bs_packed, super_scale, scale_h, x_scaled, bias_opt, d_out, d_in, num_blocks, y_out);
            break;
        default:
            e8_polytope_packed4_scaled_forward_impl<4>(q_packed4, block_scale, bs_packed, super_scale, scale_h, x_scaled, bias_opt, d_out, d_in, num_blocks, y_out);
            break;
    }
}

} // namespace weft
