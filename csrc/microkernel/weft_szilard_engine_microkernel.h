#pragma once
/**
 * WEFT AVX-512 Vectorized Szilard Information Engine & Landauer Dissipation Microkernel
 *
 * Evaluates the non-equilibrium work extraction and Landauer erasure dissipation:
 *   W_extracted = k_B * T * ln(2) * (1 - lambda_dissipation)
 *   Q_erased = k_B * T * ln(2) * (1 + S_entropy_cost)
 *   Net Efficiency = W_extracted / Q_erased
 *
 * Optimized for x86-64 Zen 4 / Sapphire Rapids using AVX-512F.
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
 * weft_szilard_engine_step_avx512:
 * Evaluates work extraction, heat dissipation, and information-to-work ratio across 16 temperatures.
 *
 * @param temperature   Array of ambient temperatures T_i (Kelvin)
 * @param lambda_fric   Frictional dissipation factor (0.0 <= lambda <= 0.5)
 * @param out_work      Output extracted work array W_i (in units of k_B)
 * @param out_heat      Output Landauer erasure heat Q_i (in units of k_B)
 * @param out_eff       Output information efficiency W / Q
 * @param n_points      Total number of points (multiple of 8)
 */
WEFT_INLINE void weft_szilard_engine_step_avx512(
    const double* __restrict temperature,
    double lambda_fric,
    double* __restrict out_work,
    double* __restrict out_heat,
    double* __restrict out_eff,
    size_t n_points
) {
    const double ln2 = 0.6931471805599453;
    const __m512d vln2 = _mm512_set1_pd(ln2);
    const __m512d vone = _mm512_set1_pd(1.0);
    const __m512d vfric = _mm512_set1_pd(lambda_fric);
    const __m512d vwork_factor = _mm512_mul_pd(vln2, _mm512_sub_pd(vone, vfric));
    const __m512d vheat_factor = _mm512_mul_pd(vln2, _mm512_add_pd(vone, vfric));
    const __m512d veff = _mm512_div_pd(vwork_factor, vheat_factor);

    size_t i = 0;
    for (; i + 7 < n_points; i += 8) {
        __m512d vt = _mm512_loadu_pd(temperature + i);

        __m512d vw = _mm512_mul_pd(vt, vwork_factor);
        __m512d vq = _mm512_mul_pd(vt, vheat_factor);

        _mm512_storeu_pd(out_work + i, vw);
        _mm512_storeu_pd(out_heat + i, vq);
        _mm512_storeu_pd(out_eff + i, veff);
    }

    // Fallback
    for (; i < n_points; ++i) {
        double t = temperature[i];
        double w = t * ln2 * (1.0 - lambda_fric);
        double q = t * ln2 * (1.0 + lambda_fric);
        out_work[i] = w;
        out_heat[i] = q;
        out_eff[i] = w / q;
    }
}

inline void weft_szilard_engine_step_scalar(
    const double* temperature,
    double lambda_fric,
    double* out_work,
    double* out_heat,
    double* out_eff,
    size_t n_points
) {
    const double ln2 = 0.6931471805599453;
    for (size_t i = 0; i < n_points; ++i) {
        double t = temperature[i];
        double w = t * ln2 * (1.0 - lambda_fric);
        double q = t * ln2 * (1.0 + lambda_fric);
        out_work[i] = w;
        out_heat[i] = q;
        out_eff[i] = w / q;
    }
}

} // namespace microkernel
} // namespace weft
