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
 * AVX-512 Vectorized Optomechanical Ponderomotive Squeezing Microkernel [52]
 *
 * Evaluates the homodyne noise spectrum of the squeezed optical field reflected from a cavity:
 *   S_min(omega) = 1.0 - (eta * C) / (1.0 + C) * 1.0 / (1.0 + (2 * omega / kappa)^2)
 *
 * @param freq_arr     Array of sideband detection frequencies omega_i >= 0
 * @param cooperativity Optomechanical cooperativity C > 0
 * @param kappa_decay  Optical cavity linewidth kappa > 0
 * @param eta_det      Detection quantum efficiency in (0, 1]
 * @param out_noise    Output quadrature noise spectrum S_min(omega)
 * @param out_squeezed Output dB of squeezing: -10 * log10(S_min)
 * @param n_points     Total number of points (multiple of 8)
 */
WEFT_INLINE void weft_optomechanical_squeezing_step_avx512(
    const double* __restrict freq_arr,
    double cooperativity,
    double kappa_decay,
    double eta_det,
    double* __restrict out_noise,
    double* __restrict out_squeezed,
    size_t n_points
) {
    const double safe_c = std::max(1e-6, cooperativity);
    const double safe_kappa = std::max(1e-6, kappa_decay);
    const double max_depth = (eta_det * safe_c) / (1.0 + safe_c);
    const double inv_half_kappa = 2.0 / safe_kappa;

    const __m512d vdepth = _mm512_set1_pd(max_depth);
    const __m512d vinv_hk = _mm512_set1_pd(inv_half_kappa);
    const __m512d vone = _mm512_set1_pd(1.0);
    const __m512d vzero = _mm512_setzero_pd();
    const double log10_factor = -10.0 / std::log(10.0);
    const __m512d vlog10_fac = _mm512_set1_pd(log10_factor);

    size_t i = 0;
    for (; i + 7 < n_points; i += 8) {
        __m512d vw = _mm512_loadu_pd(freq_arr + i);
        vw = _mm512_max_pd(vw, vzero);

        // x = 2 * omega / kappa
        __m512d vx = _mm512_mul_pd(vw, vinv_hk);
        __m512d vx2 = _mm512_mul_pd(vx, vx);

        // denom = 1 + x^2
        __m512d vdenom = _mm512_add_pd(vone, vx2);

        // reduction = max_depth / (1 + x^2)
        __m512d vred = _mm512_div_pd(vdepth, vdenom);

        // S_min = 1.0 - reduction
        __m512d vsmin = _mm512_sub_pd(vone, vred);
        vsmin = _mm512_max_pd(vsmin, _mm512_set1_pd(1e-6));

        alignas(64) double s_buf[8];
        alignas(64) double db_buf[8];
        _mm512_storeu_pd(s_buf, vsmin);

        for (int k = 0; k < 8; ++k) {
            db_buf[k] = -10.0 * std::log10(s_buf[k]);
        }

        __m512d vdb = _mm512_loadu_pd(db_buf);

        _mm512_storeu_pd(out_noise + i, vsmin);
        _mm512_storeu_pd(out_squeezed + i, vdb);
    }

    // Scalar epilogue
    for (; i < n_points; ++i) {
        double w = std::max(0.0, freq_arr[i]);
        double x = w * inv_half_kappa;
        double red = max_depth / (1.0 + x * x);
        double s = std::max(1e-6, 1.0 - red);
        out_noise[i] = s;
        out_squeezed[i] = -10.0 * std::log10(s);
    }
}

} // namespace microkernel
} // namespace weft
