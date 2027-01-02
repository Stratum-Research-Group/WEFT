#pragma once

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

#include "csrc/loader/weft_mmap_loader.h"

namespace weft {

inline float fp16_to_fp32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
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

/**
 * Evaluates a packed uint32 bipolar bitboard matvec:
 *   dst[row] = scale[row] * sum_{c=0..cols-1} x[c] * bit(W[row, c])  (+1 if bit=1 else -1)
 * using AVX-512 masked blend when available.
 */
inline void bitboard_matvec_f32(
    const uint32_t* packed,
    int64_t rows,
    int64_t cols_bits,
    const float* x,
    const float* row_scale,
    float* dst,
    bool accumulate
) {
    const int64_t words = (cols_bits + 31) / 32;
    for (int64_t r = 0; r < rows; ++r) {
        const uint32_t* row_p = packed + r * words;
        float dot = 0.0f;
#if defined(__AVX512F__)
        int64_t w = 0;
        __m512 vacc = _mm512_setzero_ps();
        for (; w < words && (w + 1) * 32 <= cols_bits; ++w) {
            uint32_t word = row_p[w];
            const float* xw = x + w * 32;
            __mmask16 m0 = static_cast<__mmask16>(word & 0xFFFFu);
            __mmask16 m1 = static_cast<__mmask16>((word >> 16) & 0xFFFFu);
            __m512 x0 = _mm512_loadu_ps(xw);
            __m512 nx0 = _mm512_sub_ps(_mm512_setzero_ps(), x0);
            vacc = _mm512_add_ps(vacc, _mm512_mask_blend_ps(m0, nx0, x0));
            __m512 x1 = _mm512_loadu_ps(xw + 16);
            __m512 nx1 = _mm512_sub_ps(_mm512_setzero_ps(), x1);
            vacc = _mm512_add_ps(vacc, _mm512_mask_blend_ps(m1, nx1, x1));
        }
        dot = _mm512_reduce_add_ps(vacc);
        for (; w < words; ++w) {
            uint32_t word = row_p[w];
            for (int b = 0; b < 32 && (w * 32 + b) < cols_bits; ++b) {
                float s = ((word >> b) & 1u) ? 1.0f : -1.0f;
                dot += x[w * 32 + b] * s;
            }
        }
#else
        for (int64_t w = 0; w < words; ++w) {
            uint32_t word = row_p[w];
            for (int b = 0; b < 32 && (w * 32 + b) < cols_bits; ++b) {
                float s = ((word >> b) & 1u) ? 1.0f : -1.0f;
                dot += x[w * 32 + b] * s;
            }
        }
#endif
        float scaled = dot * row_scale[r];
        dst[r] = accumulate ? (dst[r] + scaled) : scaled;
    }
}

/**
 * Evaluates full dual/multi-path WeftSubBitLinear directly from WeftMmapModel container views:
 *   y = sum_p ((((x * g_p) @ V_b,p) * l_p) @ U_b,p^T) * h_p + bias
 * Matches WeftSubBitLinear.forward in weft/format.py within FP16/FP32 precision (<1e-4).
 */
inline void evaluate_weft_subbit_linear(
    const WeftMmapModel& model,
    const std::string& layer_name,
    const float* x_in,
    std::vector<float>& y_out
) {
    int num_paths = 0;
    while (model.has_tensor(layer_name + ".path" + std::to_string(num_paths) + ".u_packed")) {
        ++num_paths;
    }
    if (num_paths == 0) {
        throw std::runtime_error("No subbit paths found for layer: " + layer_name);
    }

    const auto& u0 = model.get_tensor(layer_name + ".path0.u_packed");
    const auto& v0 = model.get_tensor(layer_name + ".path0.v_packed");
    const auto& l0 = model.get_tensor(layer_name + ".path0.scale_l");
    const int64_t d_out = u0.rows;
    const int64_t d_in  = v0.rows;
    const int64_t rank  = l0.size_bytes / 2;

    y_out.assign(static_cast<size_t>(d_out), 0.0f);
    std::vector<float> x_scaled(static_cast<size_t>(d_in));
    std::vector<float> z(static_cast<size_t>(rank));
    std::vector<float> h_vec(static_cast<size_t>(d_out));
    std::vector<float> l_vec(static_cast<size_t>(rank));

    for (int p = 0; p < num_paths; ++p) {
        std::string pfx = layer_name + ".path" + std::to_string(p);
        const auto& u_view = model.get_tensor(pfx + ".u_packed");
        const auto& v_view = model.get_tensor(pfx + ".v_packed");
        const auto& h_view = model.get_tensor(pfx + ".scale_h");
        const auto& l_view = model.get_tensor(pfx + ".scale_l");
        const auto& g_view = model.get_tensor(pfx + ".scale_g");

        const auto* u_ptr = reinterpret_cast<const uint32_t*>(u_view.ptr);
        const auto* v_ptr = reinterpret_cast<const uint32_t*>(v_view.ptr);
        const auto* h_fp16 = reinterpret_cast<const uint16_t*>(h_view.ptr);
        const auto* l_fp16 = reinterpret_cast<const uint16_t*>(l_view.ptr);
        const auto* g_fp16 = reinterpret_cast<const uint16_t*>(g_view.ptr);

        for (int64_t i = 0; i < d_in; ++i) {
            x_scaled[i] = x_in[i] * fp16_to_fp32(g_fp16[i]);
        }
        for (int64_t r = 0; r < rank; ++r) {
            l_vec[r] = fp16_to_fp32(l_fp16[r]);
        }
        for (int64_t o = 0; o < d_out; ++o) {
            h_vec[o] = fp16_to_fp32(h_fp16[o]);
        }

        // z[r] = sum_i (x * g)[i] * V_b[i, r] * l[r]
        // Note: V_b is stored row-major as (d_in, words), so column r is bit r across rows i!
        std::fill(z.begin(), z.end(), 0.0f);
        const int64_t words = (rank + 31) / 32;
        for (int64_t i = 0; i < d_in; ++i) {
            float xv = x_scaled[i];
            const uint32_t* vi = v_ptr + i * words;
            for (int64_t r = 0; r < rank; ++r) {
                uint32_t word = vi[r >> 5];
                float s = ((word >> (r & 31)) & 1u) ? 1.0f : -1.0f;
                z[r] += xv * s;
            }
        }
        for (int64_t r = 0; r < rank; ++r) {
            z[r] *= l_vec[r];
        }

        // y += (z @ U_b^T) * h
        bitboard_matvec_f32(u_ptr, d_out, rank, z.data(), h_vec.data(), y_out.data(), true);
    }

    if (model.has_tensor(layer_name + ".bias")) {
        const auto& b_view = model.get_tensor(layer_name + ".bias");
        const auto* b_fp16 = reinterpret_cast<const uint16_t*>(b_view.ptr);
        for (int64_t o = 0; o < d_out; ++o) {
            y_out[o] += fp16_to_fp32(b_fp16[o]);
        }
    }
}

} // namespace weft
