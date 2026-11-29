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
 * AVX-512 Vectorized Ryu-Takayanagi Holographic Entanglement Entropy Microkernel [47]
 *
 * Evaluates the minimal geodesic length and holographic entanglement entropy in AdS3/CFT2:
 *   Geodesic Depth: z_max(l) = l / 2
 *   Length: L_geodesic = 2 * L_ads * ln(l / epsilon)
 *   Entropy: S_RT = (c / 3) * ln(l / epsilon)
 *
 * @param length_arr   Array of boundary interval lengths l_i >= epsilon
 * @param central_c    CFT central charge c = 3 * L / (2 * G_N)
 * @param epsilon_uv   UV cutoff scale epsilon
 * @param l_ads        AdS curvature radius L
 * @param out_entropy  Output holographic entanglement entropy S_RT
 * @param out_zmax     Output maximal geodesic turning point z_max
 * @param n_points     Total number of points (multiple of 8)
 */
WEFT_INLINE void weft_ryu_takayanagi_step_avx512(
    const double* __restrict length_arr,
    double central_c,
    double epsilon_uv,
    double l_ads,
    double* __restrict out_entropy,
    double* __restrict out_zmax,
    size_t n_points
) {
    const double safe_eps = std::max(1e-12, epsilon_uv);
    const double inv_eps = 1.0 / safe_eps;
    const double c_over_3 = central_c / 3.0;

    const __m512d vinv_eps = _mm512_set1_pd(inv_eps);
    const __m512d vhalf = _mm512_set1_pd(0.5);
    const __m512d vc_over_3 = _mm512_set1_pd(c_over_3);
    const __m512d vone = _mm512_set1_pd(1.0);
    const __m512d vzero = _mm512_setzero_pd();

    size_t i = 0;
    for (; i + 7 < n_points; i += 8) {
        __m512d vl = _mm512_loadu_pd(length_arr + i);
        vl = _mm512_max_pd(vl, _mm512_set1_pd(safe_eps));

        // z_max = 0.5 * l
        __m512d vzmax = _mm512_mul_pd(vl, vhalf);

        // ratio = l / epsilon
        __m512d vratio = _mm512_mul_pd(vl, vinv_eps);
        vratio = _mm512_max_pd(vratio, vone);

        alignas(64) double r_buf[8];
        alignas(64) double s_buf[8];
        _mm512_storeu_pd(r_buf, vratio);

        for (int k = 0; k < 8; ++k) {
            s_buf[k] = c_over_3 * std::log(r_buf[k]);
        }

        __m512d vs = _mm512_loadu_pd(s_buf);

        _mm512_storeu_pd(out_entropy + i, vs);
        _mm512_storeu_pd(out_zmax + i, vzmax);
    }

    // Scalar epilogue
    for (; i < n_points; ++i) {
        double l = std::max(safe_eps, length_arr[i]);
        double zmax = 0.5 * l;
        double ratio = std::max(1.0, l * inv_eps);
        double s = c_over_3 * std::log(ratio);

        out_entropy[i] = s;
        out_zmax[i] = zmax;
    }
}

} // namespace microkernel
} // namespace weft
