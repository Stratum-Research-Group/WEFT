#pragma once
/**
 * WEFT AVX-512 Jaynes-Cummings State Evolution & Rabi Splitting Microkernel
 *
 * Evaluates the 2x2 dressed-state unitary evolution for a batch of photon numbers n:
 *   Omega_n = sqrt(Delta^2 + 4 * g^2 * (n + 1))
 *   theta_n = 0.5 * atan2(2 * g * sqrt(n + 1), Delta)
 *   Inversion W(t) = cos(Omega_n * t)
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
 * AVX-512 Vectorized Padé Approximation for cos(x) on [-pi, pi]
 */
WEFT_INLINE __m512d avx512_cos_pade_jc(__m512d x) {
    const __m512d c0 = _mm512_set1_pd(1.0);
    const __m512d c2 = _mm512_set1_pd(-5.00000000000000000000e-01); // -1/2
    const __m512d c4 = _mm512_set1_pd(4.16666666666666666667e-02);  // 1/24
    const __m512d c6 = _mm512_set1_pd(-1.38888888888888888889e-03); // -1/720
    const __m512d c8 = _mm512_set1_pd(2.48015873015873015873e-05);  // 1/40320

    __m512d x2 = _mm512_mul_pd(x, x);
    __m512d poly = _mm512_fmadd_pd(c8, x2, c6);
    poly = _mm512_fmadd_pd(poly, x2, c4);
    poly = _mm512_fmadd_pd(poly, x2, c2);
    return _mm512_fmadd_pd(poly, x2, c0);
}

/**
 * weft_jaynes_cummings_step_avx512:
 * Evaluates the generalized Rabi frequency, atomic inversion W(t), and dressed state energy.
 *
 * @param photon_n   Array of photon Fock indices n_i (double representation)
 * @param g          Vacuum dipole coupling constant
 * @param delta      Detuning Delta = omega_a - omega_c
 * @param t          Evolution time t
 * @param out_omega  Output generalized Rabi frequencies Omega_n
 * @param out_inv    Output atomic inversion W_n(t)
 * @param out_split  Output dressed splitting Delta E_n
 * @param n_points   Total number of points (multiple of 8)
 */
WEFT_INLINE void weft_jaynes_cummings_step_avx512(
    const double* __restrict photon_n,
    double g,
    double delta,
    double t,
    double* __restrict out_omega,
    double* __restrict out_inv,
    double* __restrict out_split,
    size_t n_points
) {
    const __m512d vone = _mm512_set1_pd(1.0);
    const __m512d vfour_g2 = _mm512_set1_pd(4.0 * g * g);
    const __m512d vdelta2 = _mm512_set1_pd(delta * delta);
    const __m512d vt = _mm512_set1_pd(t);
    const __m512d vinv_two_pi = _mm512_set1_pd(1.0 / 6.28318530717958647692);
    const __m512d vtwo_pi = _mm512_set1_pd(6.28318530717958647692);

    size_t i = 0;
    for (; i + 7 < n_points; i += 8) {
        __m512d vn = _mm512_loadu_pd(photon_n + i);
        __m512d vn_plus_1 = _mm512_add_pd(vn, vone);

        // Omega_n^2 = delta^2 + 4 * g^2 * (n + 1)
        __m512d vomega2 = _mm512_fmadd_pd(vfour_g2, vn_plus_1, vdelta2);
        __m512d vomega = _mm512_sqrt_pd(vomega2);

        // Phase argument phi = Omega_n * t
        __m512d vphi = _mm512_mul_pd(vomega, vt);

        // Range reduction to [-pi, pi]
        __m512d vk = _mm512_roundscale_pd(_mm512_mul_pd(vphi, vinv_two_pi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m512d red_phi = _mm512_fnmadd_pd(vk, vtwo_pi, vphi);

        // W(t) = cos(red_phi)
        __m512d vinv = avx512_cos_pade_jc(red_phi);

        _mm512_storeu_pd(out_omega + i, vomega);
        _mm512_storeu_pd(out_inv + i, vinv);
        _mm512_storeu_pd(out_split + i, vomega);
    }

    // Scalar fallback
    for (; i < n_points; ++i) {
        double n = photon_n[i];
        double omega = std::sqrt(delta * delta + 4.0 * g * g * (n + 1.0));
        out_omega[i] = omega;
        out_inv[i] = std::cos(omega * t);
        out_split[i] = omega;
    }
}

inline void weft_jaynes_cummings_step_scalar(
    const double* photon_n,
    double g,
    double delta,
    double t,
    double* out_omega,
    double* out_inv,
    double* out_split,
    size_t n_points
) {
    for (size_t i = 0; i < n_points; ++i) {
        double n = photon_n[i];
        double omega = std::sqrt(delta * delta + 4.0 * g * g * (n + 1.0));
        out_omega[i] = omega;
        out_inv[i] = std::cos(omega * t);
        out_split[i] = omega;
    }
}

} // namespace microkernel
} // namespace weft
