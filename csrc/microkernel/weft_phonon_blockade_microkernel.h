#pragma once

#include <immintrin.h>
#include <cstddef>
#include <cmath>
#include <algorithm>

#ifndef WEFT_INLINE
#if defined(_MSC_VER)
#define WEFT_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define WEFT_INLINE inline __attribute__((always_inline))
#else
#define WEFT_INLINE inline
#endif
#endif

namespace weft {
namespace microkernel {

/**
 * AVX-512 Vectorized Phonon Blockade g^(2)(0) Microkernel [53]
 *
 * Evaluates the non-linear second-order equal-time correlation function g^(2)(0):
 *   g^(2)(0) = gamma_m^2 / (4 * chi^2 + gamma_m^2 + 8 * Drive^2)
 *
 * @param drive_arr    Array of resonant coherent drive amplitudes E_i >= 0
 * @param chi_kerr     Single-phonon Kerr non-linearity chi > 0
 * @param gamma_m      Mechanical damping rate gamma_m > 0
 * @param out_g2       Output second-order correlation g^(2)(0) in [0, 1]
 * @param out_blockade Output blockade fidelity: 1.0 - g^(2)(0)
 * @param n_points     Total number of points (multiple of 8)
 */
WEFT_INLINE void weft_phonon_blockade_step_avx512(
    const double* __restrict drive_arr,
    double chi_kerr,
    double gamma_m,
    double* __restrict out_g2,
    double* __restrict out_blockade,
    size_t n_points
) {
    const double gamma2 = gamma_m * gamma_m;
    const double chi2 = chi_kerr * chi_kerr;
    const double base_denom = 4.0 * chi2 + gamma2;

    const __m512d vgamma2 = _mm512_set1_pd(gamma2);
    const __m512d vbase_denom = _mm512_set1_pd(base_denom);
    const __m512d veight = _mm512_set1_pd(8.0);
    const __m512d vone = _mm512_set1_pd(1.0);
    const __m512d vzero = _mm512_setzero_pd();

    size_t i = 0;
    for (; i + 7 < n_points; i += 8) {
        __m512d ve = _mm512_loadu_pd(drive_arr + i);
        ve = _mm512_max_pd(ve, vzero);

        // e^2
        __m512d ve2 = _mm512_mul_pd(ve, ve);

        // denom = 4 * chi^2 + gamma^2 + 8 * e^2
        __m512d vdenom = _mm512_fmadd_pd(veight, ve2, vbase_denom);

        // g^(2)(0) = gamma^2 / denom
        __m512d vg2 = _mm512_div_pd(vgamma2, vdenom);
        vg2 = _mm512_min_pd(vg2, vone);

        // blockade = 1.0 - g^(2)(0)
        __m512d vblock = _mm512_sub_pd(vone, vg2);

        _mm512_storeu_pd(out_g2 + i, vg2);
        _mm512_storeu_pd(out_blockade + i, vblock);
    }

    // Scalar epilogue
    for (; i < n_points; ++i) {
        double e = std::max(0.0, drive_arr[i]);
        double denom = base_denom + 8.0 * e * e;
        double g2 = std::min(1.0, gamma2 / denom);
        out_g2[i] = g2;
        out_blockade[i] = 1.0 - g2;
    }
}

} // namespace microkernel
} // namespace weft
