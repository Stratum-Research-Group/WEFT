#pragma once
/**
 * WEFT AVX-512 Vectorized Stochastic Quantum Trajectory Microkernel
 *
 * Evaluates the continuous measurement backaction update for a qubit state:
 *   rho_11(t + dt) = rho_11 + [-gamma * rho_11 * (1 - rho_11) * dt + sqrt(eta) * rho_11 * (1 - rho_11) * dW]
 *   ensures trace preservation rho_00 + rho_11 = 1.0.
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
 * weft_quantum_trajectory_step_avx512:
 * Evaluates stochastic state update across 16 parallel trajectories.
 *
 * @param rho_11_in   Array of excited state populations rho_11 in [0, 1]
 * @param dW_noise    Array of Wiener noise increments dW_i
 * @param dt          Time step dt
 * @param gamma       Measurement collapse rate
 * @param eta         Detector quantum efficiency in [0, 1]
 * @param out_rho_11  Output updated populations rho_11(t + dt)
 * @param out_signal  Output homodyne measurement current dy_t
 * @param n_points    Total number of points (multiple of 8)
 */
WEFT_INLINE void weft_quantum_trajectory_step_avx512(
    const double* __restrict rho_11_in,
    const double* __restrict dW_noise,
    double dt,
    double gamma,
    double eta,
    double* __restrict out_rho_11,
    double* __restrict out_signal,
    size_t n_points
) {
    const __m512d vone = _mm512_set1_pd(1.0);
    const __m512d vzero = _mm512_setzero_pd();
    const __m512d vdt = _mm512_set1_pd(dt);
    const __m512d vgamma = _mm512_set1_pd(gamma);
    const double sqrt_eta = std::sqrt(eta);
    const __m512d vsqrt_eta = _mm512_set1_pd(sqrt_eta);
    const double inv_sqrt_8eta = 1.0 / std::sqrt(8.0 * std::max(0.01, eta));
    const __m512d vinv_noise = _mm512_set1_pd(inv_sqrt_8eta);

    size_t i = 0;
    for (; i + 7 < n_points; i += 8) {
        __m512d vr = _mm512_loadu_pd(rho_11_in + i);
        __m512d vdw = _mm512_loadu_pd(dW_noise + i);

        // Variance factor: var = r * (1 - r)
        __m512d vvar = _mm512_mul_pd(vr, _mm512_sub_pd(vone, vr));

        // Deterministic drift: -gamma * var * dt
        __m512d vdrift = _mm512_mul_pd(_mm512_mul_pd(vgamma, vvar), vdt);

        // Stochastic diffusion: sqrt_eta * 2.0 * var * dW
        __m512d vdiff = _mm512_mul_pd(_mm512_mul_pd(_mm512_mul_pd(_mm512_set1_pd(2.0), vsqrt_eta), vvar), vdw);

        // Update rho_11: r_new = r - drift + diff
        __m512d vnew = _mm512_add_pd(_mm512_sub_pd(vr, vdrift), vdiff);
        // Clamp to [0, 1]
        vnew = _mm512_min_pd(vone, _mm512_max_pd(vzero, vnew));

        // Signal: dy = (2 * r - 1) * dt + dW / sqrt(8*eta)
        __m512d vsig_drift = _mm512_mul_pd(_mm512_sub_pd(_mm512_mul_pd(_mm512_set1_pd(2.0), vr), vone), vdt);
        __m512d vsig = _mm512_fmadd_pd(vinv_noise, vdw, vsig_drift);

        _mm512_storeu_pd(out_rho_11 + i, vnew);
        _mm512_storeu_pd(out_signal + i, vsig);
    }

    // Fallback
    for (; i < n_points; ++i) {
        double r = rho_11_in[i];
        double dw = dW_noise[i];
        double var = r * (1.0 - r);
        double drift = gamma * var * dt;
        double diff = 2.0 * sqrt_eta * var * dw;
        double r_new = std::min(1.0, std::max(0.0, r - drift + diff));
        out_rho_11[i] = r_new;
        out_signal[i] = (2.0 * r - 1.0) * dt + dw * inv_sqrt_8eta;
    }
}

inline void weft_quantum_trajectory_step_scalar(
    const double* rho_11_in,
    const double* dW_noise,
    double dt,
    double gamma,
    double eta,
    double* out_rho_11,
    double* out_signal,
    size_t n_points
) {
    const double sqrt_eta = std::sqrt(eta);
    const double inv_sqrt_8eta = 1.0 / std::sqrt(8.0 * std::max(0.01, eta));
    for (size_t i = 0; i < n_points; ++i) {
        double r = rho_11_in[i];
        double dw = dW_noise[i];
        double var = r * (1.0 - r);
        double drift = gamma * var * dt;
        double diff = 2.0 * sqrt_eta * var * dw;
        double r_new = std::min(1.0, std::max(0.0, r - drift + diff));
        out_rho_11[i] = r_new;
        out_signal[i] = (2.0 * r - 1.0) * dt + dw * inv_sqrt_8eta;
    }
}

} // namespace microkernel
} // namespace weft
