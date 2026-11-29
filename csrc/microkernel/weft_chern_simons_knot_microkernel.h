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
 * AVX-512 Vectorized Chern-Simons Wilson Loop Knot Invariant Microkernel [49]
 *
 * Evaluates the Kauffman bracket skein amplitudes for Wilson loop knot networks in 3D gravity:
 *   Skein parameter A = exp(i * pi / (2 * (k + 2))) -> real projection A_eff = cos(pi / (2*(k+2)))
 *   Unknot loop weight: d = -(A^2 + A^-2)
 *   State-sum amplitude: <K> = A^(n_plus - n_minus) * d^(n_loops - 1)
 *
 * @param cross_arr    Array of net writhe crossings (n_plus - n_minus)
 * @param loop_arr     Array of independent loop counts n_loops >= 1
 * @param level_k      Chern-Simons level k > 0
 * @param out_bracket  Output real Kauffman bracket invariant amplitude
 * @param out_weight   Output loop factor d^(n_loops - 1)
 * @param n_points     Total number of points (multiple of 8)
 */
WEFT_INLINE void weft_chern_simons_knot_step_avx512(
    const double* __restrict cross_arr,
    const double* __restrict loop_arr,
    double level_k,
    double* __restrict out_bracket,
    double* __restrict out_weight,
    size_t n_points
) {
    const double pi = 3.14159265358979323846;
    const double safe_k = std::max(1.0, level_k);
    const double theta = pi / (2.0 * (safe_k + 2.0));
    const double a_eff = std::cos(theta);
    // Unknot circle factor d_eff = |2 * cos(2 * theta)|
    const double d_eff = std::max(0.1, std::fabs(2.0 * std::cos(2.0 * theta)));

    const __m512d va = _mm512_set1_pd(a_eff);
    const __m512d vd = _mm512_set1_pd(d_eff);
    const __m512d vone = _mm512_set1_pd(1.0);
    const __m512d vzero = _mm512_setzero_pd();

    size_t i = 0;
    for (; i + 7 < n_points; i += 8) {
        __m512d vcross = _mm512_loadu_pd(cross_arr + i);
        __m512d vloop = _mm512_loadu_pd(loop_arr + i);
        vloop = _mm512_max_pd(vloop, vone);

        // loop_exp = n_loops - 1
        __m512d vlexp = _mm512_sub_pd(vloop, vone);

        alignas(64) double c_buf[8];
        alignas(64) double l_buf[8];
        alignas(64) double b_buf[8];
        alignas(64) double w_buf[8];

        _mm512_storeu_pd(c_buf, vcross);
        _mm512_storeu_pd(l_buf, vlexp);

        for (int k = 0; k < 8; ++k) {
            double a_term = std::pow(a_eff, c_buf[k]);
            double d_term = std::pow(d_eff, l_buf[k]);
            w_buf[k] = d_term;
            b_buf[k] = a_term * d_term;
        }

        __m512d vb = _mm512_loadu_pd(b_buf);
        __m512d vw = _mm512_loadu_pd(w_buf);

        _mm512_storeu_pd(out_bracket + i, vb);
        _mm512_storeu_pd(out_weight + i, vw);
    }

    // Scalar epilogue
    for (; i < n_points; ++i) {
        double c = cross_arr[i];
        double l = std::max(0.0, loop_arr[i] - 1.0);
        double a_term = std::pow(a_eff, c);
        double d_term = std::pow(d_eff, l);
        out_weight[i] = d_term;
        out_bracket[i] = a_term * d_term;
    }
}

} // namespace microkernel
} // namespace weft
