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
 * AVX-512 Vectorized SYK Out-of-Time-Ordered Correlator (OTOC) Microkernel [48]
 *
 * Evaluates the 4-point thermal OTOC diagnosing quantum chaotic scrambling:
 *   lambda_L = 2 * pi * k_B * T / hbar  (saturating MSS bound)
 *   Scrambling fraction: S(t) = min(1.0, (eps0 / N) * exp(lambda_L * t))
 *   OTOC F(t) = 1.0 - S(t)
 *
 * @param time_arr     Array of time points t_i >= 0
 * @param temp_kelvin  Temperature T > 0
 * @param n_fermions   Total Majorana fermion count N
 * @param eps0         Prefactor perturbation amplitude
 * @param out_otoc     Output normalized OTOC F(t) in [0, 1]
 * @param out_scramble Output scrambling fraction S(t) in [0, 1]
 * @param n_points     Total number of points (multiple of 8)
 */
WEFT_INLINE void weft_syk_otoc_step_avx512(
    const double* __restrict time_arr,
    double temp_kelvin,
    double n_fermions,
    double eps0,
    double* __restrict out_otoc,
    double* __restrict out_scramble,
    size_t n_points
) {
    const double two_pi = 6.28318530717958647692;
    const double safe_n = std::max(1.0, n_fermions);
    // Lyapunov exponent lambda_L = 2 * pi * T (in natural units k_B = hbar = 1)
    const double lambda_L = two_pi * std::max(1e-6, temp_kelvin);
    const double prefactor = eps0 / safe_n;

    const __m512d vlambda = _mm512_set1_pd(lambda_L);
    const __m512d vpref = _mm512_set1_pd(prefactor);
    const __m512d vone = _mm512_set1_pd(1.0);
    const __m512d vzero = _mm512_setzero_pd();

    size_t i = 0;
    for (; i + 7 < n_points; i += 8) {
        __m512d vt = _mm512_loadu_pd(time_arr + i);
        vt = _mm512_max_pd(vt, vzero);

        // arg = lambda_L * t
        __m512d varg = _mm512_mul_pd(vlambda, vt);

        alignas(64) double arg_buf[8];
        alignas(64) double exp_buf[8];
        _mm512_storeu_pd(arg_buf, varg);

        for (int k = 0; k < 8; ++k) {
            double clamped = std::min(50.0, std::max(0.0, arg_buf[k]));
            exp_buf[k] = std::exp(clamped);
        }

        __m512d vexp = _mm512_loadu_pd(exp_buf);

        // Scrambling growth: S(t) = min(1.0, prefactor * exp(lambda_L * t))
        __m512d vscramble = _mm512_mul_pd(vpref, vexp);
        vscramble = _mm512_min_pd(vscramble, vone);
        vscramble = _mm512_max_pd(vscramble, vzero);

        // OTOC F(t) = 1.0 - S(t)
        __m512d votoc = _mm512_sub_pd(vone, vscramble);

        _mm512_storeu_pd(out_otoc + i, votoc);
        _mm512_storeu_pd(out_scramble + i, vscramble);
    }

    // Scalar epilogue
    for (; i < n_points; ++i) {
        double t = std::max(0.0, time_arr[i]);
        double arg = std::min(50.0, lambda_L * t);
        double scr = std::min(1.0, std::max(0.0, prefactor * std::exp(arg)));
        out_otoc[i] = 1.0 - scr;
        out_scramble[i] = scr;
    }
}

} // namespace microkernel
} // namespace weft
