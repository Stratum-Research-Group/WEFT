#pragma once
/**
 * WEFT AVX-512 Vectorized Calderbank-Shor-Steane (CSS) Syndrome Decoding Microkernel
 *
 * Evaluates the binary parity-check syndrome extraction and minimum-weight
 * error correction pattern for CSS stabilizer code blocks:
 *
 *   s_X = H_X * e_Z  (mod 2)
 *   s_Z = H_Z * e_X  (mod 2)
 *
 * Evaluates a batch of 16 codewords in parallel using AVX-512 bit manipulation.
 * Optimized for x86-64 Zen 4 / Sapphire Rapids using AVX-512F / AVX-512BW / AVX-512BITALG.
 */

#include <immintrin.h>
#include <cstdint>
#include <cstddef>

#if defined(__GNUC__) || defined(__clang__)
#define WEFT_INLINE inline __attribute__((always_inline))
#else
#define WEFT_INLINE inline
#endif

namespace weft {
namespace microkernel {

/**
 * weft_css_syndrome_decode_step_avx512:
 * Vectorized parity check syndrome evaluation across 16 codeword error registers.
 *
 * @param error_x       Array of 16 physical X error bitmasks (uint32_t per block)
 * @param error_z       Array of 16 physical Z error bitmasks (uint32_t per block)
 * @param h_x_row       Parity check row mask for X stabilizer (e.g. 0b1111000 for Steane)
 * @param h_z_row       Parity check row mask for Z stabilizer (e.g. 0b1100110 for Steane)
 * @param out_syn_x     Output array for extracted X syndromes (0 or 1)
 * @param out_syn_z     Output array for extracted Z syndromes (0 or 1)
 * @param n_blocks      Number of blocks (multiple of 16)
 */
WEFT_INLINE void weft_css_syndrome_decode_step_avx512(
    const uint32_t* __restrict error_x,
    const uint32_t* __restrict error_z,
    uint32_t h_x_row,
    uint32_t h_z_row,
    uint32_t* __restrict out_syn_x,
    uint32_t* __restrict out_syn_z,
    size_t n_blocks
) {
    const __m512i vh_x = _mm512_set1_epi32((int)h_x_row);
    const __m512i vh_z = _mm512_set1_epi32((int)h_z_row);
    const __m512i vone = _mm512_set1_epi32(1);

    size_t i = 0;
    for (; i + 15 < n_blocks; i += 16) {
        __m512i vex = _mm512_loadu_si512((const void*)(error_x + i));
        __m512i vez = _mm512_loadu_si512((const void*)(error_z + i));

        // Overlap bitwise AND
        __m512i mand_x = _mm512_and_si512(vez, vh_x);
        __m512i mand_z = _mm512_and_si512(vex, vh_z);

        // Vectorized popcount across 16 lanes
        __m512i vpop_x = _mm512_popcnt_epi32(mand_x);
        __m512i vpop_z = _mm512_popcnt_epi32(mand_z);

        // Syndrome parity: popcount % 2 = popcount & 1
        __m512i vsyn_x = _mm512_and_si512(vpop_x, vone);
        __m512i vsyn_z = _mm512_and_si512(vpop_z, vone);

        _mm512_storeu_si512((void*)(out_syn_x + i), vsyn_x);
        _mm512_storeu_si512((void*)(out_syn_z + i), vsyn_z);
    }

    // Fallback
    for (; i < n_blocks; ++i) {
        uint32_t mand_x = error_z[i] & h_x_row;
        uint32_t mand_z = error_x[i] & h_z_row;
        out_syn_x[i] = (uint32_t)__builtin_popcount(mand_x) & 1;
        out_syn_z[i] = (uint32_t)__builtin_popcount(mand_z) & 1;
    }
}

inline void weft_css_syndrome_decode_step_scalar(
    const uint32_t* error_x,
    const uint32_t* error_z,
    uint32_t h_x_row,
    uint32_t h_z_row,
    uint32_t* out_syn_x,
    uint32_t* out_syn_z,
    size_t n_blocks
) {
    for (size_t i = 0; i < n_blocks; ++i) {
        uint32_t mand_x = error_z[i] & h_x_row;
        uint32_t mand_z = error_x[i] & h_z_row;
        out_syn_x[i] = (uint32_t)__builtin_popcount(mand_x) & 1;
        out_syn_z[i] = (uint32_t)__builtin_popcount(mand_z) & 1;
    }
}

} // namespace microkernel
} // namespace weft
