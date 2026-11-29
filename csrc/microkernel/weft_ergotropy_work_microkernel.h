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
 * AVX-512 Vectorized Quantum Ergotropy and Work Extraction Microkernel [54]
 *
 * Evaluates the total extractable ergotropy and coherent ergotropy:
 *   W_total = max(0, E_init - E_pass)
 *   W_coh   = max(0, E_deph_pass - E_pass)
 *
 * @param init_energy   Array of initial state energies E_init >= 0
 * @param deph_energy   Array of dephased passive energies E_deph_pass >= 0
 * @param pass_energy   Array of passive state energies E_pass >= 0
 * @param out_total_w   Output total ergotropy W_total >= 0
 * @param out_coh_w     Output coherent ergotropy W_coh >= 0
 * @param n_points      Total number of points (multiple of 8)
 */
WEFT_INLINE void weft_ergotropy_work_step_avx512(
    const double* __restrict init_energy,
    const double* __restrict deph_energy,
    const double* __restrict pass_energy,
    double* __restrict out_total_w,
    double* __restrict out_coh_w,
    size_t n_points
) {
    const __m512d vzero = _mm512_setzero_pd();

    size_t i = 0;
    for (; i + 7 < n_points; i += 8) {
        __m512d vi = _mm512_loadu_pd(init_energy + i);
        __m512d vd = _mm512_loadu_pd(deph_energy + i);
        __m512d vp = _mm512_loadu_pd(pass_energy + i);

        // W_total = max(0, E_init - E_pass)
        __m512d vwtot = _mm512_max_pd(vzero, _mm512_sub_pd(vi, vp));

        // W_coh = max(0, E_deph - E_pass)
        __m512d vwcoh = _mm512_max_pd(vzero, _mm512_sub_pd(vd, vp));

        _mm512_storeu_pd(out_total_w + i, vwtot);
        _mm512_storeu_pd(out_coh_w + i, vwcoh);
    }

    // Scalar epilogue
    for (; i < n_points; ++i) {
        double ei = init_energy[i];
        double ed = deph_energy[i];
        double ep = pass_energy[i];
        out_total_w[i] = std::max(0.0, ei - ep);
        out_coh_w[i] = std::max(0.0, ed - ep);
    }
}

} // namespace microkernel
} // namespace weft
