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
 * AVX-512 Vectorized Circuit Quantum Acoustodynamics (cQAD) Microkernel [51]
 *
 * Evaluates the non-local giant atom acoustic relaxation rate and SAW cavity vacuum Rabi dynamics:
 *   Phase shift: phi(omega) = omega * L0 / v_SAW
 *   Giant atom decay: Gamma(omega) = 2 * gamma0 * (1 + cos(phi(omega))) = 4 * gamma0 * cos^2(phi/2)
 *   Vacuum Rabi splitting: Omega_R(n) = 2 * g * sqrt(n + 1)
 *
 * @param freq_arr     Array of detuned transmon frequencies omega_i
 * @param l0_transit   Acoustic transit distance L0 / v_SAW
 * @param gamma0       Single-point spontaneous acoustic emission rate
 * @param g_coupling   Piezoelectric vacuum Rabi coupling rate g
 * @param out_decay    Output giant atom decay rate Gamma(omega)
 * @param out_rabi     Output vacuum Rabi splitting Omega_R
 * @param n_points     Total number of points (multiple of 8)
 */
WEFT_INLINE void weft_qad_saw_cavity_step_avx512(
    const double* __restrict freq_arr,
    double l0_transit,
    double gamma0,
    double g_coupling,
    double* __restrict out_decay,
    double* __restrict out_rabi,
    size_t n_points
) {
    const double two_g = 2.0 * g_coupling;
    const double two_gamma0 = 2.0 * gamma0;

    const __m512d vtransit = _mm512_set1_pd(l0_transit);
    const __m512d v2gamma0 = _mm512_set1_pd(two_gamma0);
    const __m512d v2g = _mm512_set1_pd(two_g);
    const __m512d vone = _mm512_set1_pd(1.0);
    const __m512d vzero = _mm512_setzero_pd();

    size_t i = 0;
    for (; i + 7 < n_points; i += 8) {
        __m512d vomega = _mm512_loadu_pd(freq_arr + i);

        // phi = omega * l0_transit
        __m512d vphi = _mm512_mul_pd(vomega, vtransit);

        alignas(64) double phi_buf[8];
        alignas(64) double cos_buf[8];
        _mm512_storeu_pd(phi_buf, vphi);

        for (int k = 0; k < 8; ++k) {
            cos_buf[k] = std::cos(phi_buf[k]);
        }

        __m512d vcos = _mm512_loadu_pd(cos_buf);

        // Gamma = 2 * gamma0 * (1.0 + cos(phi))
        __m512d vdecay = _mm512_mul_pd(v2gamma0, _mm512_add_pd(vone, vcos));
        vdecay = _mm512_max_pd(vdecay, vzero);

        _mm512_storeu_pd(out_decay + i, vdecay);
        _mm512_storeu_pd(out_rabi + i, v2g);
    }

    // Scalar epilogue
    for (; i < n_points; ++i) {
        double om = freq_arr[i];
        double phi = om * l0_transit;
        double decay = std::max(0.0, two_gamma0 * (1.0 + std::cos(phi)));
        out_decay[i] = decay;
        out_rabi[i] = two_g;
    }
}

} // namespace microkernel
} // namespace weft
