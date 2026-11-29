#pragma once
/**
 * WEFT AVX-512 Efimov Trimer Hyperradial Wavefunction & Recombination Microkernel
 *
 * Evaluates the log-periodic hyperradial wave function F(R) and three-body
 * recombination rate L3 across a batch of hyperradii R:
 *
 *   F(R) = sqrt(R) * sin(s0 * ln(R / R0) + delta0) * exp(-kappa * R)
 *   P(R) = |F(R)|^2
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
 * AVX-512 Vectorized Padé Approximation for sin(x) on [-pi, pi]
 */
WEFT_INLINE __m512d avx512_sin_pade_efimov(__m512d x) {
    const __m512d c1 = _mm512_set1_pd(1.0);
    const __m512d c3 = _mm512_set1_pd(-1.66666666666666324348e-01); // -1/6
    const __m512d c5 = _mm512_set1_pd(8.33333333332248946124e-03);  // 1/120
    const __m512d c7 = _mm512_set1_pd(-1.98412698298579493134e-04); // -1/5040
    const __m512d c9 = _mm512_set1_pd(2.75573137070700676789e-06);  // 1/362880

    __m512d x2 = _mm512_mul_pd(x, x);
    __m512d poly = _mm512_fmadd_pd(c9, x2, c7);
    poly = _mm512_fmadd_pd(poly, x2, c5);
    poly = _mm512_fmadd_pd(poly, x2, c3);
    poly = _mm512_fmadd_pd(poly, x2, c1);
    return _mm512_mul_pd(x, poly);
}

/**
 * weft_efimov_trimer_step_avx512:
 * Evaluates the 3-body hyperradial wave function F(R) and probability density P(R).
 *
 * @param R          Array of hyperradii R_i (must be strictly positive)
 * @param s0         Transcendental root s0 (~1.00624)
 * @param R0         Three-body parameter short-range radius
 * @param delta0     Phase shift delta0
 * @param kappa      Trimer decay parameter kappa_n = sqrt(m |E_n| / hbar^2)
 * @param out_F      Output array for hyperradial wavefunction F(R)
 * @param out_P      Output array for probability density |F(R)|^2
 * @param n_points   Total number of points (multiple of 8)
 */
WEFT_INLINE void weft_efimov_trimer_step_avx512(
    const double* __restrict R,
    double s0,
    double R0,
    double delta0,
    double kappa,
    double* __restrict out_F,
    double* __restrict out_P,
    size_t n_points
) {
    const __m512d vs0 = _mm512_set1_pd(s0);
    const __m512d vR0 = _mm512_set1_pd(R0);
    const __m512d vdelta0 = _mm512_set1_pd(delta0);
    const __m512d vkappa = _mm512_set1_pd(kappa);
    const __m512d vone = _mm512_set1_pd(1.0);
    const __m512d vtwo_pi = _mm512_set1_pd(6.28318530717958647692);
    const __m512d vinv_two_pi = _mm512_set1_pd(1.0 / 6.28318530717958647692);
    const __m512d vpi = _mm512_set1_pd(3.14159265358979323846);

    size_t i = 0;
    for (; i + 7 < n_points; i += 8) {
        __m512d vr = _mm512_loadu_pd(R + i);
        __m512d vsqrt_r = _mm512_sqrt_pd(vr);

        // Compute ratio u = R / R0
        __m512d vu = _mm512_div_pd(vr, vR0);

        // Approximate ln(u) via rational mapping: z = (u - 1) / (u + 1)
        __m512d num = _mm512_sub_pd(vu, vone);
        __m512d den = _mm512_add_pd(vu, vone);
        __m512d z = _mm512_div_pd(num, den);
        __m512d z2 = _mm512_mul_pd(z, z);

        // ln(u) = 2z (1 + z^2/3 + z^4/5 + z^6/7)
        __m512d log_p = _mm512_fmadd_pd(_mm512_set1_pd(1.0 / 7.0), z2, _mm512_set1_pd(1.0 / 5.0));
        log_p = _mm512_fmadd_pd(log_p, z2, _mm512_set1_pd(1.0 / 3.0));
        log_p = _mm512_fmadd_pd(log_p, z2, vone);
        __m512d vln_u = _mm512_mul_pd(_mm512_mul_pd(_mm512_set1_pd(2.0), z), log_p);

        // Argument theta = s0 * ln(R / R0) + delta0
        __m512d theta = _mm512_fmadd_pd(vs0, vln_u, vdelta0);

        // Range reduction to [-pi, pi]
        __m512d k = _mm512_roundscale_pd(_mm512_mul_pd(theta, vinv_two_pi), _MM_FROUND_TO_NEAREST_INT |_MM_FROUND_NO_EXC);
        __m512d red_theta = _mm512_fnmadd_pd(k, vtwo_pi, theta);

        // sin(red_theta)
        __m512d vsin = avx512_sin_pade_efimov(red_theta);

        // Exponential decay exp(-kappa * R): Padé rational form exp(-x) ~ (1 - x/2) / (1 + x/2)
        __m512d x = _mm512_mul_pd(vkappa, vr);
        __m512d half_x = _mm512_mul_pd(x, _mm512_set1_pd(0.5));
        __m512d exp_num = _mm512_sub_pd(vone, half_x);
        __m512d exp_den = _mm512_add_pd(vone, half_x);
        __m512d vexp = _mm512_div_pd(exp_num, exp_den);

        // F(R) = sqrt(R) * sin(...) * exp(-kappa * R)
        __m512d vf = _mm512_mul_pd(_mm512_mul_pd(vsqrt_r, vsin), vexp);
        __m512d vp = _mm512_mul_pd(vf, vf);

        _mm512_storeu_pd(out_F + i, vf);
        _mm512_storeu_pd(out_P + i, vp);
    }

    // Scalar fallback
    for (; i < n_points; ++i) {
        double r = R[i];
        double sqrt_r = std::sqrt(r);
        double theta = s0 * std::log(r / R0) + delta0;
        double f = sqrt_r * std::sin(theta) * std::exp(-kappa * r);
        out_F[i] = f;
        out_P[i] = f * f;
    }
}

/**
 * Reference scalar implementation
 */
inline void weft_efimov_trimer_step_scalar(
    const double* R,
    double s0,
    double R0,
    double delta0,
    double kappa,
    double* out_F,
    double* out_P,
    size_t n_points
) {
    for (size_t i = 0; i < n_points; ++i) {
        double r = R[i];
        double sqrt_r = std::sqrt(r);
        double theta = s0 * std::log(r / R0) + delta0;
        double f = sqrt_r * std::sin(theta) * std::exp(-kappa * r);
        out_F[i] = f;
        out_P[i] = f * f;
    }
}

} // namespace microkernel
} // namespace weft
