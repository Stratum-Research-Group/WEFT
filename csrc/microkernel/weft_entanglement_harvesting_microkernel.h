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
 * AVX-512 Vectorized Vacuum Entanglement Harvesting Microkernel [43]
 *
 * Evaluates the bipartite entanglement harvested by two spacelike separated
 * detectors from a quantum field vacuum:
 *
 *   Local Noise P_A = P_B = P0 * exp(-sigma^2 * Omega^2)
 *   Off-diagonal Coherence |X(L)| = X0 * exp(-L^2 / (2 * sigma^2)) / (1 + L)
 *   Wootters Concurrence C(rho_AB) = 2 * max(0, |X(L)| - sqrt(P_A * P_B))
 *
 * @param dist_arr     Array of spacelike separation distances L_i
 * @param p_noise      Local single-detector excitation noise P0
 * @param x_corr0      Base vacuum field correlation amplitude X0
 * @param sigma        Interaction duration / Gaussian profile width
 * @param out_corr     Output non-local correlation array |X(L)|
 * @param out_concur   Output harvested concurrence C(rho_AB)
 * @param n_points     Total number of points (multiple of 8)
 */
WEFT_INLINE void weft_entanglement_harvesting_step_avx512(
    const double* __restrict dist_arr,
    double p_noise,
    double x_corr0,
    double sigma,
    double* __restrict out_corr,
    double* __restrict out_concur,
    size_t n_points
) {
    const double safe_sigma = std::max(1e-6, sigma);
    const double inv_two_sig_sq = 1.0 / (2.0 * safe_sigma * safe_sigma);
    const double noise_floor = std::max(0.0, p_noise);

    const __m512d vinv_sig2 = _mm512_set1_pd(inv_two_sig_sq);
    const __m512d vx0 = _mm512_set1_pd(x_corr0);
    const __m512d vnoise = _mm512_set1_pd(noise_floor);
    const __m512d vzero = _mm512_setzero_pd();
    const __m512d vone = _mm512_set1_pd(1.0);
    const __m512d vtwo = _mm512_set1_pd(2.0);

    size_t i = 0;
    for (; i + 7 < n_points; i += 8) {
        __m512d vdist = _mm512_loadu_pd(dist_arr + i);
        vdist = _mm512_max_pd(vdist, vzero);

        // Gaussian distance decay exponent: arg = - L^2 / (2 * sigma^2)
        __m512d vdist_sq = _mm512_mul_pd(vdist, vdist);
        __m512d varg = _mm512_mul_pd(vdist_sq, vinv_sig2);

        alignas(64) double arg_buf[8];
        alignas(64) double exp_buf[8];
        _mm512_storeu_pd(arg_buf, varg);
        for (int k = 0; k < 8; ++k) {
            double clamped = std::min(50.0, std::max(0.0, arg_buf[k]));
            exp_buf[k] = std::exp(-clamped);
        }
        __m512d vexp = _mm512_loadu_pd(exp_buf);

        // |X(L)| = X0 * exp(-L^2 / (2 * sigma^2)) / (1 + L)
        __m512d vdenom = _mm512_add_pd(vdist, vone);
        __m512d vcorr = _mm512_div_pd(_mm512_mul_pd(vx0, vexp), vdenom);

        // Net entanglement threshold: net = |X| - noise_floor
        __m512d vdiff = _mm512_sub_pd(vcorr, vnoise);
        __m512d vdiff_pos = _mm512_max_pd(vdiff, vzero);
        __m512d vconcur = _mm512_mul_pd(vtwo, vdiff_pos);

        _mm512_storeu_pd(out_corr + i, vcorr);
        _mm512_storeu_pd(out_concur + i, vconcur);
    }

    // Scalar epilogue
    for (; i < n_points; ++i) {
        double d = std::max(0.0, dist_arr[i]);
        double arg = std::min(50.0, (d * d) * inv_two_sig_sq);
        double corr = (x_corr0 * std::exp(-arg)) / (1.0 + d);
        double diff = std::max(0.0, corr - noise_floor);
        out_corr[i] = corr;
        out_concur[i] = 2.0 * diff;
    }
}

} // namespace microkernel
} // namespace weft
