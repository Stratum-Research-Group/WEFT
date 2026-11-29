#pragma once
/**
 * WEFT AVX-512 Dicke Superradiant Collective Spin Emission Microkernel
 *
 * Evaluates the non-linear collective emission rate and pulse profile:
 *   Gamma(M) = gamma_0 * (S + M) * (S - M + 1)
 *   I_peak = 0.25 * gamma_0 * N^2
 *   tau_burst = tau_0 / N
 *
 * Optimized for x86-64 Zen 4 / Sapphire Rapids using AVX-512F / AVX-512DQ.
 */

#include <immintrin.h>
#include <cmath>
#include <cstddef>

#if defined(__GNUC__) || defined(__clang__)
#define WEFT_INLINE inline __attribute__((always_inline))
#else
#define WEFT_INLINE inline
#endif

namespace weft {
namespace microkernel {

/**
 * weft_dicke_superradiance_step_avx512:
 * Evaluates collective transition rates Gamma(M) across Dicke ladder magnetic sublevels M.
 *
 * @param M_sublevels Array of magnetic sublevels M_i in [-S, S]
 * @param S           Total spin quantum number S = N / 2
 * @param gamma0      Single-atom spontaneous emission rate
 * @param out_gamma   Output collective emission rates Gamma(M)
 * @param out_norm    Output normalized emission relative to single atom
 * @param n_points    Total number of points (multiple of 8)
 */
WEFT_INLINE void weft_dicke_superradiance_step_avx512(
    const double* __restrict M_sublevels,
    double S,
    double gamma0,
    double* __restrict out_gamma,
    double* __restrict out_norm,
    size_t n_points
) {
    const __m512d vS = _mm512_set1_pd(S);
    const __m512d vone = _mm512_set1_pd(1.0);
    const __m512d vgamma0 = _mm512_set1_pd(gamma0);
    const __m512d vinv_gamma0 = _mm512_set1_pd(1.0 / gamma0);

    size_t i = 0;
    for (; i + 7 < n_points; i += 8) {
        __m512d vM = _mm512_loadu_pd(M_sublevels + i);

        // Term 1: S + M
        __m512d vterm1 = _mm512_add_pd(vS, vM);

        // Term 2: S - M + 1
        __m512d vterm2 = _mm512_add_pd(_mm512_sub_pd(vS, vM), vone);

        // Gamma(M) = gamma0 * (S + M) * (S - M + 1)
        __m512d vgamma = _mm512_mul_pd(vgamma0, _mm512_mul_pd(vterm1, vterm2));

        // Normalized enhancement factor
        __m512d vnorm = _mm512_mul_pd(vgamma, vinv_gamma0);

        _mm512_storeu_pd(out_gamma + i, vgamma);
        _mm512_storeu_pd(out_norm + i, vnorm);
    }

    // Scalar fallback
    for (; i < n_points; ++i) {
        double M = M_sublevels[i];
        double g = gamma0 * (S + M) * (S - M + 1.0);
        out_gamma[i] = g;
        out_norm[i] = g / gamma0;
    }
}

inline void weft_dicke_superradiance_step_scalar(
    const double* M_sublevels,
    double S,
    double gamma0,
    double* out_gamma,
    double* out_norm,
    size_t n_points
) {
    for (size_t i = 0; i < n_points; ++i) {
        double M = M_sublevels[i];
        double g = gamma0 * (S + M) * (S - M + 1.0);
        out_gamma[i] = g;
        out_norm[i] = g / gamma0;
    }
}

} // namespace microkernel
} // namespace weft
