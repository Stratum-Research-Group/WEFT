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
 * AVX-512 Vectorized Holographic Bulk-to-Boundary Propagator Microkernel [46]
 *
 * Evaluates the Poincaré patch AdS bulk-to-boundary scalar propagator:
 *   K_Delta(z, x; x') = C_Delta * ( z / (z^2 + |x - x'|^2) )^Delta
 *
 * @param z_arr        Array of radial Poincaré depths z_i > 0
 * @param dist_sq      Transverse boundary distance squared |x - x'|^2
 * @param delta_conf   Conformal dimension Delta
 * @param c_norm       Prefactor normalisation C_Delta
 * @param out_prop     Output bulk-to-boundary propagator K_Delta
 * @param out_scaled   Output conformal rescaled field z^(Delta - d) * K_Delta
 * @param n_points     Total number of points (multiple of 8)
 */
WEFT_INLINE void weft_holographic_propagator_step_avx512(
    const double* __restrict z_arr,
    double dist_sq,
    double delta_conf,
    double c_norm,
    double* __restrict out_prop,
    double* __restrict out_scaled,
    size_t n_points
) {
    const double safe_d2 = std::max(0.0, dist_sq);
    const __m512d vd2 = _mm512_set1_pd(safe_d2);
    const __m512d vcnorm = _mm512_set1_pd(c_norm);
    const __m512d vdelta = _mm512_set1_pd(delta_conf);
    const __m512d veps = _mm512_set1_pd(1e-9);

    size_t i = 0;
    for (; i + 7 < n_points; i += 8) {
        __m512d vz = _mm512_loadu_pd(z_arr + i);
        vz = _mm512_max_pd(vz, veps);

        // denom = z^2 + dist_sq
        __m512d vz2 = _mm512_mul_pd(vz, vz);
        __m512d vdenom = _mm512_add_pd(vz2, vd2);

        // ratio = z / (z^2 + dist_sq)
        __m512d vratio = _mm512_div_pd(vz, vdenom);

        alignas(64) double r_buf[8];
        alignas(64) double z_buf[8];
        alignas(64) double p_buf[8];
        alignas(64) double s_buf[8];

        _mm512_storeu_pd(r_buf, vratio);
        _mm512_storeu_pd(z_buf, vz);

        for (int k = 0; k < 8; ++k) {
            double p = c_norm * std::pow(r_buf[k], delta_conf);
            p_buf[k] = p;
            s_buf[k] = p * z_buf[k];
        }

        __m512d vp = _mm512_loadu_pd(p_buf);
        __m512d vs = _mm512_loadu_pd(s_buf);

        _mm512_storeu_pd(out_prop + i, vp);
        _mm512_storeu_pd(out_scaled + i, vs);
    }

    // Scalar epilogue
    for (; i < n_points; ++i) {
        double z = std::max(1e-9, z_arr[i]);
        double denom = z * z + safe_d2;
        double ratio = z / denom;
        double p = c_norm * std::pow(ratio, delta_conf);
        out_prop[i] = p;
        out_scaled[i] = p * z;
    }
}

} // namespace microkernel
} // namespace weft
