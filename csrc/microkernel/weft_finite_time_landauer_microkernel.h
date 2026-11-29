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
 * AVX-512 Vectorized Finite-Time Landauer Dissipation Microkernel [55]
 *
 * Evaluates the finite-time information erasure work and excess dissipation:
 *   W_diss(tau)  = C / tau
 *   W_total(tau) = k_B T ln(2) + C / tau
 *
 * @param duration_arr Array of erasure protocol durations tau_i > 0 (ns)
 * @param kb_t_ln2     Quasistatic Landauer bound k_B T ln(2) >= 0 (micro-eV)
 * @param friction_cap Dissipation capacity C > 0 (micro-eV * ns)
 * @param out_total_w  Output total work W_total >= k_B T ln(2)
 * @param out_diss_w   Output excess dissipation W_diss >= 0
 * @param n_points     Total number of points (multiple of 8)
 */
WEFT_INLINE void weft_finite_time_landauer_step_avx512(
    const double* __restrict duration_arr,
    double kb_t_ln2,
    double friction_cap,
    double* __restrict out_total_w,
    double* __restrict out_diss_w,
    size_t n_points
) {
    const __m512d vlandauer = _mm512_set1_pd(kb_t_ln2);
    const __m512d vcap = _mm512_set1_pd(friction_cap);
    const __m512d veps = _mm512_set1_pd(1e-9);

    size_t i = 0;
    for (; i + 7 < n_points; i += 8) {
        __m512d vtau = _mm512_loadu_pd(duration_arr + i);
        vtau = _mm512_max_pd(vtau, veps);

        // W_diss = C / tau
        __m512d vwdiss = _mm512_div_pd(vcap, vtau);

        // W_total = k_B T ln(2) + W_diss
        __m512d vwtotal = _mm512_add_pd(vlandauer, vwdiss);

        _mm512_storeu_pd(out_total_w + i, vwtotal);
        _mm512_storeu_pd(out_diss_w + i, vwdiss);
    }

    // Scalar epilogue
    for (; i < n_points; ++i) {
        double tau = std::max(1e-9, duration_arr[i]);
        double wdiss = friction_cap / tau;
        out_diss_w[i] = wdiss;
        out_total_w[i] = kb_t_ln2 + wdiss;
    }
}

} // namespace microkernel
} // namespace weft
