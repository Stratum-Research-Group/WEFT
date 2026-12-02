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

    for (int64_t o = 0; o < d_out; ++o) {
        const int8_t* q_row = q_int8 + o * padded_in;
        const float* bs_row = block_scale + o * num_blocks;
        float row_acc = 0.0f;

#if defined(__AVX512F__)
        int64_t b = 0;
        __m512 vacc = _mm512_setzero_ps();
        const __m512 half = _mm512_set1_ps(0.5f);
        for (; b + 2 <= num_blocks; b += 2) {
            __m128i qi8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q_row + b * 8));
            __m512i qi32 = _mm512_cvtepi8_epi32(qi8);
            __m512 qf = _mm512_mul_ps(_mm512_cvtepi32_ps(qi32), half);
            __m512 xv = _mm512_loadu_ps(x_scaled.data() + b * 8);
            alignas(64) float bscales[16];
            float bs0 = bs_row[b];
            float bs1 = bs_row[b + 1];
            for (int k = 0; k < 8; ++k) {
                bscales[k] = bs0;
                bscales[k + 8] = bs1;
            }
            __m512 vb = _mm512_load_ps(bscales);
            vacc = _mm512_fmadd_ps(_mm512_mul_ps(qf, vb), xv, vacc);
        }
        row_acc = _mm512_reduce_add_ps(vacc);
        for (; b < num_blocks; ++b) {
            float bsum = 0.0f;
            for (int k = 0; k < 8; ++k) {
                bsum += 0.5f * static_cast<float>(q_row[b * 8 + k]) * x_scaled[b * 8 + k];
            }
            row_acc += bsum * bs_row[b];
        }
#else
        for (int64_t b = 0; b < num_blocks; ++b) {
            float bsum = 0.0f;
            for (int k = 0; k < 8; ++k) {
                bsum += 0.5f * static_cast<float>(q_row[b * 8 + k]) * x_scaled[b * 8 + k];
            }
            row_acc += bsum * bs_row[b];
        }
#endif
        float val = row_acc * scale_h[o];
        if (bias_opt) val += bias_opt[o];
        y_out[o] = val;
    }
}

} // namespace weft
