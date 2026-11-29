#pragma once
/**
 * WEFT AVX-512 Rydberg Blockade Interaction & Pair-State Shift Microkernel
 *
 * Evaluates the non-linear van der Waals interaction shift:
 *   Delta_E(R) = C_6 / R^6
 *   Blockade fraction B(R) = 1.0 / (1.0 + (R / R_b)^6)
 *   R_b = (C_6 / (hbar * Omega))^(1/6)
 *
 * Optimized for x86-64 Zen 4 / Sapphire Rapids using AVX-512F.
 */

#include <immintrin.h>
#include <cmath>
#include <cstddef>

#if defined(__GNUC__) || defined(__clang__)
#define WEFT_INLINE inline __attribute__((always_inline))
#else
#define WEFT_INLINE inline
#endif

namespace weft {
namespace microkernel {

/**
 * weft_rydberg_blockade_step_avx512:
 * Vectorized evaluation of interatomic interaction shifts and blockade factors.
 *
 * @param separation   Array of interatomic distances R_i (micrometers)
 * @param c6           Dispersion coefficient C_6 (GHz * um^6)
 * @param rabi         Drive Rabi frequency Omega (GHz)
 * @param out_shift    Output interaction energy shift array Delta_E (GHz)
 * @param out_blockade Output blockade probability fraction B(R) in [0, 1]
 * @param n_points     Total number of points (multiple of 8)
 */
WEFT_INLINE void weft_rydberg_blockade_step_avx512(
    const double* __restrict separation,
    double c6,
    double rabi,
    double* __restrict out_shift,
    double* __restrict out_blockade,
    size_t n_points
) {
    const __m512d vc6 = _mm512_set1_pd(c6);
    const __m512d vrabi = _mm512_set1_pd(rabi);
    const __m512d vone = _mm512_set1_pd(1.0);
    // rb^6 = c6 / rabi
    const double rb6 = c6 / rabi;
    const __m512d vrb6 = _mm512_set1_pd(rb6);

    size_t i = 0;
    for (; i + 7 < n_points; i += 8) {
        __m512d vr = _mm512_loadu_pd(separation + i);
        __m512d vr2 = _mm512_mul_pd(vr, vr);
        __m512d vr6 = _mm512_mul_pd(vr2, _mm512_mul_pd(vr2, vr2));

        // Delta_E = C6 / R^6
        __m512d vshift = _mm512_div_pd(vc6, vr6);

        // Blockade fraction B(R) = 1.0 / (1.0 + R^6 / R_b^6)
        __m512d vratio = _mm512_div_pd(vr6, vrb6);
        __m512d vblockade = _mm512_div_pd(vone, _mm512_add_pd(vone, vratio));

        _mm512_storeu_pd(out_shift + i, vshift);
        _mm512_storeu_pd(out_blockade + i, vblockade);
    }

    // Scalar fallback
    for (; i < n_points; ++i) {
        double r = separation[i];
        double r6 = r * r * r * r * r * r;
        out_shift[i] = c6 / r6;
        out_blockade[i] = 1.0 / (1.0 + r6 / rb6);
    }
}

inline void weft_rydberg_blockade_step_scalar(
    const double* separation,
    double c6,
    double rabi,
    double* out_shift,
    double* out_blockade,
    size_t n_points
) {
    const double rb6 = c6 / rabi;
    for (size_t i = 0; i < n_points; ++i) {
        double r = separation[i];
        double r6 = r * r * r * r * r * r;
        out_shift[i] = c6 / r6;
        out_blockade[i] = 1.0 / (1.0 + r6 / rb6);
    }
}

} // namespace microkernel
} // namespace weft
