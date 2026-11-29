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
 * AVX-512 Vectorized Traversable Wormhole Teleportation Microkernel [45]
 *
 * Evaluates the quantum state transmission fidelity through a traversable wormhole:
 *   Horizon Shift |Delta U| = g * coupling * exp(-t_w / t_scramble)
 *   Traversable condition: |Delta U| > u0_probe
 *   Fidelity F = 1 / (1 + exp(-alpha * (|Delta U| - u0_probe)))
 *
 * @param coupling_arr Array of double-trace coupling strengths h_i
 * @param u0_probe     Initial probe light-cone coordinate U0
 * @param g_coupling   Coupling gain factor
 * @param alpha        Sigmoid steepness parameter
 * @param out_shift    Output Kruskal horizon shift |Delta U|
 * @param out_fidelity Output quantum state teleportation fidelity F in [0, 1]
 * @param n_points     Total number of points (multiple of 8)
 */
WEFT_INLINE void weft_wormhole_teleportation_step_avx512(
    const double* __restrict coupling_arr,
    double u0_probe,
    double g_coupling,
    double alpha,
    double* __restrict out_shift,
    double* __restrict out_fidelity,
    size_t n_points
) {
    const __m512d vu0 = _mm512_set1_pd(u0_probe);
    const __m512d vg = _mm512_set1_pd(g_coupling);
    const __m512d valpha = _mm512_set1_pd(alpha);
    const __m512d vone = _mm512_set1_pd(1.0);
    const __m512d vzero = _mm512_setzero_pd();

    size_t i = 0;
    for (; i + 7 < n_points; i += 8) {
        __m512d vh = _mm512_loadu_pd(coupling_arr + i);
        vh = _mm512_max_pd(vh, vzero);

        // Horizon shift: |Delta U| = g * h
        __m512d vshift = _mm512_mul_pd(vg, vh);

        // arg = alpha * (|Delta U| - u0)
        __m512d vdiff = _mm512_sub_pd(vshift, vu0);
        __m512d varg = _mm512_mul_pd(valpha, vdiff);

        alignas(64) double arg_buf[8];
        alignas(64) double fid_buf[8];
        _mm512_storeu_pd(arg_buf, varg);
        for (int k = 0; k < 8; ++k) {
            double clamped = std::min(50.0, std::max(-50.0, -arg_buf[k]));
            fid_buf[k] = 1.0 / (1.0 + std::exp(clamped));
        }
        __m512d vfid = _mm512_loadu_pd(fid_buf);

        _mm512_storeu_pd(out_shift + i, vshift);
        _mm512_storeu_pd(out_fidelity + i, vfid);
    }

    // Scalar epilogue
    for (; i < n_points; ++i) {
        double h = std::max(0.0, coupling_arr[i]);
        double shift = g_coupling * h;
        double diff = shift - u0_probe;
        double clamped = std::min(50.0, std::max(-50.0, -alpha * diff));
        double fid = 1.0 / (1.0 + std::exp(clamped));

        out_shift[i] = shift;
        out_fidelity[i] = fid;
    }
}

} // namespace microkernel
} // namespace weft
