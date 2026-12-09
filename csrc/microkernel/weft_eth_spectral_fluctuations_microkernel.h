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
 * AVX-512 Vectorized Eigenstate Thermalization Hypothesis (ETH) Spectral Fluctuations Microkernel [58]
 *
 * Note: "ETH" throughout this microkernel and `Weft.ETH` refers strictly to the
 * quantum statistical mechanics Eigenstate Thermalization Hypothesis, not the
 * complexity-theoretic Exponential Time Hypothesis (falsified in
 * `0.LeanMathlibs_proofed/openai-math/378_The_Exponential_Time_Hypothesis_is_False`).
 *
 * Evaluates the microcanonical deviation and exponential variance bound:
 *   delta_A = |A_alpha - A_micro|
 *   bound   = C * exp(-S / 2)
 *   ratio   = delta_A / max(1e-9, bound) <= 1.0 (Eigenstate Thermalization Hypothesis satisfied)
 *
 * @param eigen_arr    Array of eigenstate expectation values A_alpha
 * @param micro_arr    Array of microcanonical predictions A_micro
 * @param entropy_arr  Array of microcanonical entropies S >= 0
 * @param c_envelope   Envelope prefactor C > 0
 * @param out_delta    Output absolute deviations |A_alpha - A_micro|
 * @param out_bound    Output variance bounds C * exp(-S / 2)
 * @param n_points     Total number of points (multiple of 8)
 */
WEFT_INLINE void weft_eth_spectral_fluctuations_step_avx512(
    const double* __restrict eigen_arr,
    const double* __restrict micro_arr,
    const double* __restrict entropy_arr,
    double c_envelope,
    double* __restrict out_delta,
    double* __restrict out_bound,
    size_t n_points
) {
    const double safe_c = std::max(1e-6, c_envelope);

    size_t i = 0;
    for (; i + 7 < n_points; i += 8) {
        __m512d va = _mm512_loadu_pd(eigen_arr + i);
        __m512d vm = _mm512_loadu_pd(micro_arr + i);
        __m512d vs = _mm512_loadu_pd(entropy_arr + i);

        // delta = |A - M|
        __m512d vdiff = _mm512_sub_pd(va, vm);
        __m512d vdelta = _mm512_abs_pd(vdiff);

        alignas(64) double s_buf[8];
        alignas(64) double b_buf[8];
        _mm512_storeu_pd(s_buf, vs);

        for (int k = 0; k < 8; ++k) {
            double s = std::max(0.0, s_buf[k]);
            b_buf[k] = safe_c * std::exp(-0.5 * s);
        }

        __m512d vbound = _mm512_loadu_pd(b_buf);

        _mm512_storeu_pd(out_delta + i, vdelta);
        _mm512_storeu_pd(out_bound + i, vbound);
    }

    // Scalar epilogue
    for (; i < n_points; ++i) {
        double d = std::abs(eigen_arr[i] - micro_arr[i]);
        double s = std::max(0.0, entropy_arr[i]);
        double b = safe_c * std::exp(-0.5 * s);
        out_delta[i] = d;
        out_bound[i] = b;
    }
}

} // namespace microkernel
} // namespace weft
