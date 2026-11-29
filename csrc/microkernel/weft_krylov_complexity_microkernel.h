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
 * AVX-512 Vectorized Krylov Operator Growth Complexity Microkernel [61]
 *
 * Evaluates exact UOGH continuum Krylov complexity and initial survival probability:
 *   K(t)  = eta * sinh^2(alpha * t)
 *   P0(t) = sech^(2 * eta)(alpha * t) = (1.0 + sinh^2(alpha * t))^(-eta)
 *
 * @param time_arr         Array of evolution times t_i >= 0
 * @param alpha_growth     Lanczos linear growth slope alpha >= 0
 * @param eta_degeneracy   Representation parameter eta > 0
 * @param out_complexity   Output Krylov complexity K(t) >= 0
 * @param out_survival_p0  Output initial operator survival P0(t) in (0, 1]
 * @param n_points         Total number of time points
 */
WEFT_INLINE void weft_krylov_complexity_step_avx512(
    const double* __restrict time_arr,
    double alpha_growth,
    double eta_degeneracy,
    double* __restrict out_complexity,
    double* __restrict out_survival_p0,
    size_t n_points
) {
    const double safe_alpha = std::max(0.0, alpha_growth);
    const double safe_eta = std::max(1e-6, eta_degeneracy);

    const __m512d veta = _mm512_set1_pd(safe_eta);
    const __m512d vone = _mm512_set1_pd(1.0);
    const __m512d vzero = _mm512_setzero_pd();

    alignas(64) double t_buf[8];
    alignas(64) double sh_buf[8];
    alignas(64) double ch2_buf[8];
    alignas(64) double p0_buf[8];

    size_t i = 0;
    for (; i + 7 < n_points; i += 8) {
        _mm512_store_pd(t_buf, _mm512_loadu_pd(time_arr + i));
        for (int k = 0; k < 8; ++k) {
            double t = std::max(0.0, t_buf[k]);
            sh_buf[k] = std::sinh(safe_alpha * t);
        }

        __m512d vsh = _mm512_load_pd(sh_buf);
        __m512d vsh2 = _mm512_mul_pd(vsh, vsh);
        __m512d vk = _mm512_max_pd(_mm512_mul_pd(veta, vsh2), vzero);
        __m512d vch2 = _mm512_add_pd(vone, vsh2);

        _mm512_store_pd(ch2_buf, vch2);
        for (int k = 0; k < 8; ++k) {
            p0_buf[k] = std::pow(ch2_buf[k], -safe_eta);
        }
        __m512d vp0 = _mm512_min_pd(_mm512_load_pd(p0_buf), vone);

        _mm512_storeu_pd(out_complexity + i, vk);
        _mm512_storeu_pd(out_survival_p0 + i, vp0);
    }

    // Scalar epilogue
    for (; i < n_points; ++i) {
        double t = std::max(0.0, time_arr[i]);
        double sh = std::sinh(safe_alpha * t);
        double sh2 = sh * sh;
        double k_val = std::max(0.0, safe_eta * sh2);
        double ch2 = 1.0 + sh2;
        double p0 = std::min(1.0, std::pow(ch2, -safe_eta));
        out_complexity[i] = k_val;
        out_survival_p0[i] = p0;
    }
}

} // namespace microkernel
} // namespace weft
