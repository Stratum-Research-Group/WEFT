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
 * AVX-512 Vectorized Hawking Radiation Page Curve Microkernel [44]
 *
 * Evaluates the unitary entanglement entropy evolution of black hole radiation:
 *   S_Hawking(t) = S0 * (t / t_evap)
 *   S_BH(t) = S0 * (1 - t / t_evap)^(2/3)
 *   S_Page(t) = min(S_Hawking(t), S_BH(t))
 *
 * @param time_arr     Array of time points t_i
 * @param s0_initial   Initial Bekenstein-Hawking entropy S_BH(0)
 * @param t_evap       Total black hole evaporation lifetime
 * @param out_thermal  Output naive monotonically rising Hawking entropy
 * @param out_bh       Output shrinking Bekenstein-Hawking area entropy
 * @param out_page     Output unitary Page curve entropy S_Page(t)
 * @param n_points     Total number of points (multiple of 8)
 */
WEFT_INLINE void weft_page_curve_step_avx512(
    const double* __restrict time_arr,
    double s0_initial,
    double t_evap,
    double* __restrict out_thermal,
    double* __restrict out_bh,
    double* __restrict out_page,
    size_t n_points
) {
    const double safe_tevap = std::max(1e-9, t_evap);
    const double inv_tevap = 1.0 / safe_tevap;

    const __m512d vs0 = _mm512_set1_pd(s0_initial);
    const __m512d vinv_tevap = _mm512_set1_pd(inv_tevap);
    const __m512d vone = _mm512_set1_pd(1.0);
    const __m512d vzero = _mm512_setzero_pd();
    const __m512d vtwo_thirds = _mm512_set1_pd(2.0 / 3.0);

    size_t i = 0;
    for (; i + 7 < n_points; i += 8) {
        __m512d vt = _mm512_loadu_pd(time_arr + i);
        vt = _mm512_max_pd(vt, vzero);

        // Normalized fraction: frac = t / t_evap
        __m512d vfrac = _mm512_mul_pd(vt, vinv_tevap);
        vfrac = _mm512_min_pd(vfrac, vone);

        // S_Hawking = S0 * frac
        __m512d vsth = _mm512_mul_pd(vs0, vfrac);

        // S_BH = S0 * (1 - frac)^(2/3)
        __m512d vrem = _mm512_sub_pd(vone, vfrac);
        vrem = _mm512_max_pd(vrem, vzero);

        alignas(64) double rem_buf[8];
        alignas(64) double bh_buf[8];
        _mm512_storeu_pd(rem_buf, vrem);
        for (int k = 0; k < 8; ++k) {
            bh_buf[k] = s0_initial * std::pow(rem_buf[k], 2.0 / 3.0);
        }
        __m512d vsbh = _mm512_loadu_pd(bh_buf);

        // S_Page = min(S_Hawking, S_BH)
        __m512d vspage = _mm512_min_pd(vsth, vsbh);

        _mm512_storeu_pd(out_thermal + i, vsth);
        _mm512_storeu_pd(out_bh + i, vsbh);
        _mm512_storeu_pd(out_page + i, vspage);
    }

    // Scalar epilogue
    for (; i < n_points; ++i) {
        double t = std::max(0.0, time_arr[i]);
        double frac = std::min(1.0, t * inv_tevap);
        double sth = s0_initial * frac;
        double sbh = s0_initial * std::pow(std::max(0.0, 1.0 - frac), 2.0 / 3.0);
        double spage = std::min(sth, sbh);

        out_thermal[i] = sth;
        out_bh[i] = sbh;
        out_page[i] = spage;
    }
}

} // namespace microkernel
} // namespace weft
