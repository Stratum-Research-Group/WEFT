#pragma once
/**
 * WEFT AVX-512 Vectorized Quantum Otto Heat Engine & Curzon-Ahlborn Microkernel
 *
 * Evaluates the 4-stroke quantum Otto cycle work output and efficiencies:
 *   eta_Otto = 1.0 - (omega_C / omega_H)
 *   eta_CA = 1.0 - sqrt(T_C / T_H)
 *   eta_Carnot = 1.0 - (T_C / T_H)
 *   Work = hbar * (omega_H - omega_C) * (n_H - n_C)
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
 * weft_quantum_otto_step_avx512:
 * Evaluates quantum Otto work, efficiency, and Curzon-Ahlborn bound across 16 compression ratios.
 *
 * @param omega_h_arr  Array of hot compression frequencies omega_H
 * @param omega_c      Fixed cold frequency omega_C
 * @param th           Hot reservoir temperature T_H
 * @param tc           Cold reservoir temperature T_C
 * @param out_work     Output extracted work per cycle W_i
 * @param out_eta_otto Output quantum Otto efficiency eta_Otto
 * @param out_eta_ca   Output Curzon-Ahlborn efficiency eta_CA
 * @param n_points     Total number of points (multiple of 8)
 */
WEFT_INLINE void weft_quantum_otto_step_avx512(
    const double* __restrict omega_h_arr,
    double omega_c,
    double th,
    double tc,
    double* __restrict out_work,
    double* __restrict out_eta_otto,
    double* __restrict out_eta_ca,
    size_t n_points
) {
    const __m512d vomega_c = _mm512_set1_pd(omega_c);
    const __m512d vone = _mm512_set1_pd(1.0);
    const double eta_ca = 1.0 - std::sqrt(tc / th);
    const __m512d veta_ca = _mm512_set1_pd(eta_ca);
    // Population factor proxy: (th / omega_h - tc / omega_c)
    const __m512d vth = _mm512_set1_pd(th);
    const __m512d vtc = _mm512_set1_pd(tc);

    size_t i = 0;
    for (; i + 7 < n_points; i += 8) {
        __m512d voh = _mm512_loadu_pd(omega_h_arr + i);

        // eta_Otto = 1 - omega_C / omega_H
        __m512d vratio = _mm512_div_pd(vomega_c, voh);
        __m512d veta = _mm512_sub_pd(vone, vratio);

        // delta_omega = omega_H - omega_C
        __m512d vdiff_omega = _mm512_sub_pd(voh, vomega_c);

        // Approximate work: (omega_H - omega_C) * (T_H / omega_H - T_C / omega_C)
        __m512d vnh = _mm512_div_pd(vth, voh);
        __m512d vnc = _mm512_div_pd(vtc, vomega_c);
        __m512d vdelta_n = _mm512_sub_pd(vnh, vnc);
        __m512d vwork = _mm512_mul_pd(vdiff_omega, vdelta_n);

        _mm512_storeu_pd(out_work + i, vwork);
        _mm512_storeu_pd(out_eta_otto + i, veta);
        _mm512_storeu_pd(out_eta_ca + i, veta_ca);
    }

    // Fallback
    for (; i < n_points; ++i) {
        double oh = omega_h_arr[i];
        double eta = 1.0 - omega_c / oh;
        double delta_n = th / oh - tc / omega_c;
        double w = (oh - omega_c) * delta_n;
        out_work[i] = w;
        out_eta_otto[i] = eta;
        out_eta_ca[i] = eta_ca;
    }
}

inline void weft_quantum_otto_step_scalar(
    const double* omega_h_arr,
    double omega_c,
    double th,
    double tc,
    double* out_work,
    double* out_eta_otto,
    double* out_eta_ca,
    size_t n_points
) {
    const double eta_ca = 1.0 - std::sqrt(tc / th);
    for (size_t i = 0; i < n_points; ++i) {
        double oh = omega_h_arr[i];
        double eta = 1.0 - omega_c / oh;
        double delta_n = th / oh - tc / omega_c;
        double w = (oh - omega_c) * delta_n;
        out_work[i] = w;
        out_eta_otto[i] = eta;
        out_eta_ca[i] = eta_ca;
    }
}

} // namespace microkernel
} // namespace weft
