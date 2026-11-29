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
 * AVX-512 Thermal Rectification Diode Microkernel [57]
 * Per lane: T_h = T_c + dT,  J_F = k dT (1 + chi T_h),  J_R = k dT (1 + chi T_c)
 *   R = J_F / J_R = (1 + chi (T_c + dT)) / (1 + chi T_c)   (>= 1, ->1 as dT->0)
 *   eta = (J_F - J_R)/(J_F + J_R)  in [0,1)
 * Requires kappa_0 > 0, chi >= 0, t_cold >= 0, dT >= 0.
 */
WEFT_INLINE void weft_thermal_rectification_step_avx512(
    const double* __restrict delta_t_arr,
    double kappa_0,
    double chi_nonlin,
    double t_cold,
    double* __restrict out_ratio_r,
    double* __restrict out_eff_eta,
    size_t n_points
) {
    const double chi = std::max(0.0, chi_nonlin);
    const double tc = std::max(0.0, t_cold);
    const double den_r = 1.0 + chi * tc;
    const __m512d vchi = _mm512_set1_pd(chi);
    const __m512d vdenr = _mm512_set1_pd(den_r);
    const __m512d vone = _mm512_set1_pd(1.0);
    const __m512d vtc = _mm512_set1_pd(tc);
    const __m512d vzero = _mm512_setzero_pd();
    (void)kappa_0; // cancels in both R and eta

    size_t i = 0;
    for (; i + 7 < n_points; i += 8) {
        __m512d vdt = _mm512_max_pd(_mm512_loadu_pd(delta_t_arr + i), vzero);
        __m512d vden_f = _mm512_fmadd_pd(vchi, _mm512_add_pd(vtc, vdt), vone);
        __m512d vratio = _mm512_div_pd(vden_f, vdenr);
        __m512d veta = _mm512_div_pd(_mm512_sub_pd(vden_f, vdenr), _mm512_add_pd(vden_f, vdenr));
        _mm512_storeu_pd(out_ratio_r + i, vratio);
        _mm512_storeu_pd(out_eff_eta + i, veta);
    }
    for (; i < n_points; ++i) {
        double dt = std::max(0.0, delta_t_arr[i]);
        double den_f = 1.0 + chi * (tc + dt);
        out_ratio_r[i] = den_f / den_r;
        out_eff_eta[i] = (den_f - den_r) / (den_f + den_r);
    }
}

} // namespace microkernel
} // namespace weft
