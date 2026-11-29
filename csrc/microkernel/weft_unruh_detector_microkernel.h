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
 * AVX-512 Vectorized Unruh-DeWitt Accelerated Detector Microkernel [42]
 *
 * Evaluates the transition rate of a pointlike monopole detector undergoing
 * constant proper acceleration a, coupled to a massless scalar field:
 *
 *   T_U = hbar * a / (2 * pi * c * k_B)
 *   Gamma(Omega) = lambda^2 * Omega / (2 * pi * c^2) * 1 / (exp(Omega / (k_B * T_U)) - 1)
 *   Gamma(-Omega) = lambda^2 * Omega / (2 * pi * c^2) * exp(Omega / (k_B * T_U)) / (exp(Omega / (k_B * T_U)) - 1)
 *
 * @param omega_arr   Array of detector energy gaps Omega_i (rad/s or scaled)
 * @param accel       Proper acceleration a > 0
 * @param lambda      Interaction coupling constant
 * @param out_exc     Output excitation transition rate Gamma(Omega)
 * @param out_deexc   Output de-excitation transition rate Gamma(-Omega)
 * @param out_ratio   Output KMS detailed balance ratio Gamma(Omega) / Gamma(-Omega)
 * @param n_points    Total number of points (multiple of 8)
 */
WEFT_INLINE void weft_unruh_detector_step_avx512(
    const double* __restrict omega_arr,
    double accel,
    double lambda,
    double* __restrict out_exc,
    double* __restrict out_deexc,
    double* __restrict out_ratio,
    size_t n_points
) {
    const double two_pi = 6.28318530717958647692;
    const double safe_accel = std::max(1e-9, accel);
    // Thermal scale factor: beta = 2 * pi * c / a (c = 1 units)
    const double beta = two_pi / safe_accel;
    const double prefactor = (lambda * lambda) / (two_pi);

    const __m512d vbeta = _mm512_set1_pd(beta);
    const __m512d vpref = _mm512_set1_pd(prefactor);
    const __m512d vone = _mm512_set1_pd(1.0);
    const __m512d vzero = _mm512_setzero_pd();
    const __m512d veps = _mm512_set1_pd(1e-12);

    size_t i = 0;
    for (; i + 7 < n_points; i += 8) {
        __m512d vomega = _mm512_loadu_pd(omega_arr + i);
        vomega = _mm512_max_pd(vomega, veps);

        // x = beta * omega
        __m512d vx = _mm512_mul_pd(vbeta, vomega);

        // Clamped exponential exp(x) via scalar fallback / Padé
        alignas(64) double x_buf[8];
        alignas(64) double exp_buf[8];
        _mm512_storeu_pd(x_buf, vx);
        for (int k = 0; k < 8; ++k) {
            double clamped_x = std::min(50.0, std::max(-50.0, x_buf[k]));
            exp_buf[k] = std::exp(clamped_x);
        }
        __m512d vexp = _mm512_loadu_pd(exp_buf);

        // denom = exp(x) - 1
        __m512d vdenom = _mm512_sub_pd(vexp, vone);
        vdenom = _mm512_max_pd(vdenom, veps);

        // Gamma(Omega) = prefactor * Omega / (exp(x) - 1)
        __m512d vexc = _mm512_div_pd(_mm512_mul_pd(vpref, vomega), vdenom);

        // Gamma(-Omega) = prefactor * Omega * exp(x) / (exp(x) - 1)
        __m512d vdeexc = _mm512_mul_pd(vexc, vexp);

        // KMS ratio = Gamma(Omega) / Gamma(-Omega) = 1 / exp(x)
        __m512d vratio = _mm512_div_pd(vone, vexp);

        _mm512_storeu_pd(out_exc + i, vexc);
        _mm512_storeu_pd(out_deexc + i, vdeexc);
        _mm512_storeu_pd(out_ratio + i, vratio);
    }

    // Scalar epilogue
    for (; i < n_points; ++i) {
        double om = std::max(1e-12, omega_arr[i]);
        double x = std::min(50.0, std::max(-50.0, beta * om));
        double ex = std::exp(x);
        double denom = std::max(1e-12, ex - 1.0);
        double exc = prefactor * om / denom;
        double deexc = exc * ex;
        out_exc[i] = exc;
        out_deexc[i] = deexc;
        out_ratio[i] = 1.0 / ex;
    }
}

} // namespace microkernel
} // namespace weft
