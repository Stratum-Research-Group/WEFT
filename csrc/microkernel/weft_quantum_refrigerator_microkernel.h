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
 * AVX-512 Vectorized Autonomous Quantum Absorption Refrigerator Microkernel [56]
 *
 * Evaluates steady-state cooling flux and COP:
 *   COP = omega_c / omega_h
 *   J_c = g^2 * gamma_eff * (n_c * n_h * (n_a + 1) - (n_c + 1) * (n_h + 1) * n_a) * omega_c
 *
 * @param omega_c_arr  Array of cold mode frequencies omega_c > 0 (GHz)
 * @param omega_h      Hot mode frequency omega_h > 0 (GHz)
 * @param pop_bias     Thermal population bias term: n_c * n_h * (n_a + 1) - (n_c + 1) * (n_h + 1) * n_a
 * @param g_eff        Effective trilinear coupling strength g > 0
 * @param out_cop      Output Coefficient of Performance COP = omega_c / omega_h
 * @param out_flux_c   Output cold reservoir heat flux J_c >= 0
 * @param n_points     Total number of points (multiple of 8)
 */
WEFT_INLINE void weft_quantum_refrigerator_step_avx512(
    const double* __restrict omega_c_arr,
    double omega_h,
    double pop_bias,
    double g_eff,
    double* __restrict out_cop,
    double* __restrict out_flux_c,
    size_t n_points
) {
    const double inv_omega_h = 1.0 / std::max(1e-6, omega_h);
    const double rate_factor = g_eff * g_eff * std::max(0.0, pop_bias);

    const __m512d vinv_wh = _mm512_set1_pd(inv_omega_h);
    const __m512d vrate = _mm512_set1_pd(rate_factor);
    const __m512d vzero = _mm512_setzero_pd();

    size_t i = 0;
    for (; i + 7 < n_points; i += 8) {
        __m512d vwc = _mm512_loadu_pd(omega_c_arr + i);
        vwc = _mm512_max_pd(vwc, vzero);

        // COP = omega_c / omega_h
        __m512d vcop = _mm512_mul_pd(vwc, vinv_wh);

        // J_c = rate_factor * omega_c
        __m512d vjc = _mm512_mul_pd(vwc, vrate);

        _mm512_storeu_pd(out_cop + i, vcop);
        _mm512_storeu_pd(out_flux_c + i, vjc);
    }

    // Scalar epilogue
    for (; i < n_points; ++i) {
        double wc = std::max(0.0, omega_c_arr[i]);
        out_cop[i] = wc * inv_omega_h;
        out_flux_c[i] = wc * rate_factor;
    }
}

} // namespace microkernel
} // namespace weft
