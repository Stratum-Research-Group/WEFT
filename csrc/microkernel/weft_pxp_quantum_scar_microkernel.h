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
 * AVX-512 Vectorized PXP Quantum Many-Body Scar Fidelity Microkernel [60]
 *
 * Evaluates the Z2 Néel scar return fidelity and thermal leakage:
 *   F(t) = cos^(2 * n_dimers)(0.5 * omega_rabi * t) * exp(-gamma_leak * t)
 *   L(t) = 1.0 - F(t)
 *
 * Uses binary exponentiation in AVX-512 registers for `cos^(2 * n_dimers)` so
 * both vector lanes and scalar epilogue follow an identical squaring schedule.
 *
 * @param time_arr     Array of evolution times t_i >= 0
 * @param omega_rabi   Effective scar Rabi frequency Omega
 * @param gamma_leak   Matrix-element leakage rate gamma >= 0
 * @param n_dimers     Number of Rydberg blockade dimers N = L / 2 >= 1
 * @param out_fidelity Output fidelity F(t) in [0, 1]
 * @param out_leakage  Output thermal leakage L(t) = 1 - F(t) in [0, 1]
 * @param n_points     Total number of time points
 */
WEFT_INLINE void weft_pxp_quantum_scar_step_avx512(
    const double* __restrict time_arr,
    double omega_rabi,
    double gamma_leak,
    int n_dimers,
    double* __restrict out_fidelity,
    double* __restrict out_leakage,
    size_t n_points
) {
    const double safe_gamma = std::max(0.0, gamma_leak);
    const int safe_dimers = std::max(1, n_dimers);
    const double half_omega = 0.5 * omega_rabi;

    const __m512d vone = _mm512_set1_pd(1.0);
    const __m512d vzero = _mm512_setzero_pd();

    alignas(64) double t_buf[8];
    alignas(64) double cos_buf[8];
    alignas(64) double exp_buf[8];

    size_t i = 0;
    for (; i + 7 < n_points; i += 8) {
        _mm512_store_pd(t_buf, _mm512_loadu_pd(time_arr + i));
        for (int k = 0; k < 8; ++k) {
            double t = std::max(0.0, t_buf[k]);
            cos_buf[k] = std::cos(half_omega * t);
            exp_buf[k] = std::exp(-safe_gamma * t);
        }

        __m512d vcos = _mm512_load_pd(cos_buf);
        __m512d vexp = _mm512_load_pd(exp_buf);

        // Compute (cos^2)^safe_dimers via binary exponentiation in registers
        __m512d vbase = _mm512_mul_pd(vcos, vcos);
        __m512d vpow = vone;
        int e = safe_dimers;
        while (e > 0) {
            if (e & 1) {
                vpow = _mm512_mul_pd(vpow, vbase);
            }
            e >>= 1;
            if (e > 0) {
                vbase = _mm512_mul_pd(vbase, vbase);
            }
        }

        __m512d vf = _mm512_mul_pd(vpow, vexp);
        vf = _mm512_min_pd(_mm512_max_pd(vf, vzero), vone);
        __m512d vleak = _mm512_sub_pd(vone, vf);

        _mm512_storeu_pd(out_fidelity + i, vf);
        _mm512_storeu_pd(out_leakage + i, vleak);
    }

    // Scalar epilogue
    for (; i < n_points; ++i) {
        double t = std::max(0.0, time_arr[i]);
        double c = std::cos(half_omega * t);
        double base = c * c;
        double pow_c = 1.0;
        int e = safe_dimers;
        while (e > 0) {
            if (e & 1) {
                pow_c *= base;
            }
            e >>= 1;
            if (e > 0) {
                base *= base;
            }
        }
        double f = std::min(1.0, std::max(0.0, pow_c * std::exp(-safe_gamma * t)));
        out_fidelity[i] = f;
        out_leakage[i] = 1.0 - f;
    }
}

} // namespace microkernel
} // namespace weft
