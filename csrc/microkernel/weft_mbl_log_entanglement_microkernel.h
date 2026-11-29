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
 * AVX-512 Vectorized MBL Logarithmic Entanglement Growth Microkernel [59]
 *
 * Evaluates the time-dependent entanglement entropy in the localized phase:
 *   S(t) = min(S_sat, S_0 + xi * log(1.0 + J_0 * t / hbar))
 *
 * @param time_arr     Array of post-quench times t_i >= 0
 * @param s_initial    Initial product-state entropy S_0 >= 0
 * @param s_saturation Saturation entropy bound S_sat >= S_0
 * @param xi_loc       Localization length xi > 0
 * @param j0_rate      Effective interaction coupling J_0 / hbar > 0
 * @param out_entropy  Output von Neumann entanglement entropy S(t)
 * @param out_fraction Output saturation fraction S(t) / S_sat in [0, 1]
 * @param n_points     Total number of points (multiple of 8)
 */
WEFT_INLINE void weft_mbl_log_entanglement_step_avx512(
    const double* __restrict time_arr,
    double s_initial,
    double s_saturation,
    double xi_loc,
    double j0_rate,
    double* __restrict out_entropy,
    double* __restrict out_fraction,
    size_t n_points
) {
    const double safe_sat = std::max(1e-6, s_saturation);
    const double inv_sat = 1.0 / safe_sat;

    alignas(64) double t_buf[8];
    alignas(64) double ent_buf[8];
    alignas(64) double frac_buf[8];

    size_t i = 0;
    for (; i + 7 < n_points; i += 8) {
        _mm512_storeu_pd(t_buf, _mm512_loadu_pd(time_arr + i));

        for (int k = 0; k < 8; ++k) {
            double t = std::max(0.0, t_buf[k]);
            double log_term = std::log1p(j0_rate * t);
            double s = std::min(s_saturation, s_initial + xi_loc * log_term);
            ent_buf[k] = s;
            frac_buf[k] = s * inv_sat;
        }

        _mm512_storeu_pd(out_entropy + i, _mm512_loadu_pd(ent_buf));
        _mm512_storeu_pd(out_fraction + i, _mm512_loadu_pd(frac_buf));
    }

    // Scalar epilogue
    for (; i < n_points; ++i) {
        double t = std::max(0.0, time_arr[i]);
        double log_term = std::log1p(j0_rate * t);
        double s = std::min(s_saturation, s_initial + xi_loc * log_term);
        out_entropy[i] = s;
        out_fraction[i] = s * inv_sat;
    }
}

} // namespace microkernel
} // namespace weft
