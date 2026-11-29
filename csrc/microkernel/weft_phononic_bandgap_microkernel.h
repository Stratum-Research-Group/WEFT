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
 * AVX-512 Vectorized Topological Phononic Bandgap Microkernel [50]
 *
 * Evaluates the dual-valley acoustic dispersion spectrum across the Brillouin zone:
 *   omega_upper(k) = sqrt( v_D^2 * |delta_k|^2 + m^2 )
 *   omega_lower(k) = -sqrt( v_D^2 * |delta_k|^2 + m^2 )  (or midgap shifted)
 *   Delta_omega = 2 * m  (topological bandgap width)
 *
 * @param k_mag_arr    Array of momentum offsets |delta_k|_i from the valley center
 * @param v_dirac      Acoustic Dirac sound velocity v_D > 0
 * @param mass_m       Inversion symmetry breaking mass gap m >= 0
 * @param out_upper    Output upper acoustic band frequency omega_+
 * @param out_gap      Output acoustic bandgap width Delta_omega = 2 * m
 * @param n_points     Total number of points (multiple of 8)
 */
WEFT_INLINE void weft_phononic_bandgap_step_avx512(
    const double* __restrict k_mag_arr,
    double v_dirac,
    double mass_m,
    double* __restrict out_upper,
    double* __restrict out_gap,
    size_t n_points
) {
    const double safe_v = std::max(1.0, v_dirac);
    const double v2 = safe_v * safe_v;
    const double m2 = mass_m * mass_m;
    const double gap_val = 2.0 * mass_m;

    const __m512d vv2 = _mm512_set1_pd(v2);
    const __m512d vm2 = _mm512_set1_pd(m2);
    const __m512d vgap = _mm512_set1_pd(gap_val);
    const __m512d vzero = _mm512_setzero_pd();

    size_t i = 0;
    for (; i + 7 < n_points; i += 8) {
        __m512d vk = _mm512_loadu_pd(k_mag_arr + i);
        vk = _mm512_max_pd(vk, vzero);

        // k^2
        __m512d vk2 = _mm512_mul_pd(vk, vk);

        // radicand = v_D^2 * k^2 + m^2
        __m512d vrad = _mm512_fmadd_pd(vv2, vk2, vm2);

        // omega_+ = sqrt(radicand)
        __m512d vomega = _mm512_sqrt_pd(vrad);

        _mm512_storeu_pd(out_upper + i, vomega);
        _mm512_storeu_pd(out_gap + i, vgap);
    }

    // Scalar epilogue
    for (; i < n_points; ++i) {
        double k = std::max(0.0, k_mag_arr[i]);
        double omega = std::sqrt(v2 * k * k + m2);
        out_upper[i] = omega;
        out_gap[i] = gap_val;
    }
}

} // namespace microkernel
} // namespace weft
