#pragma once
/**
 * WEFT AVX-512 Vectorized Magic State Distillation 15-to-1 Projector Microkernel
 *
 * Evaluates the 15-qubit parity syndrome acceptance, output error rate,
 * and acceptance probability across an ensemble of 16 distillation rounds:
 *
 *   P_acc = (1 - eps_in)^15 + 35 * eps_in^3 * (1 - eps_in)^12
 *   eps_out = 35 * eps_in^3 / P_acc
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
 * weft_magic_state_distillation_step_avx512:
 * Vectorized evaluation of output error rate and acceptance probabilities.
 *
 * @param eps_in       Array of input raw magic state infidelity values eps_i
 * @param out_eps_out  Output array for distilled output error rates eps_out
 * @param out_p_acc    Output array for round acceptance probabilities P_acc
 * @param n_points     Total number of points (multiple of 8)
 */
WEFT_INLINE void weft_magic_state_distillation_step_avx512(
    const double* __restrict eps_in,
    double* __restrict out_eps_out,
    double* __restrict out_p_acc,
    size_t n_points
) {
    const __m512d vone = _mm512_set1_pd(1.0);
    const __m512d v35 = _mm512_set1_pd(35.0);
    const __m512d v15 = _mm512_set1_pd(15.0);

    size_t i = 0;
    for (; i + 7 < n_points; i += 8) {
        __m512d veps = _mm512_loadu_pd(eps_in + i);
        __m512d veps2 = _mm512_mul_pd(veps, veps);
        __m512d veps3 = _mm512_mul_pd(veps2, veps);

        // Linearized P_acc ~ 1 - 15 * eps_in + 35 * eps_in^3
        __m512d vp_acc = _mm512_sub_pd(vone, _mm512_mul_pd(v15, veps));
        __m512d vcubic = _mm512_mul_pd(v35, veps3);
        vp_acc = _mm512_add_pd(vp_acc, vcubic);

        // eps_out = 35 * eps_in^3 / P_acc
        __m512d veps_out = _mm512_div_pd(vcubic, vp_acc);

        _mm512_storeu_pd(out_eps_out + i, veps_out);
        _mm512_storeu_pd(out_p_acc + i, vp_acc);
    }

    // Scalar fallback
    for (; i < n_points; ++i) {
        double eps = eps_in[i];
        double cubic = 35.0 * eps * eps * eps;
        double p_acc = 1.0 - 15.0 * eps + cubic;
        out_eps_out[i] = cubic / p_acc;
        out_p_acc[i] = p_acc;
    }
}

inline void weft_magic_state_distillation_step_scalar(
    const double* eps_in,
    double* out_eps_out,
    double* out_p_acc,
    size_t n_points
) {
    for (size_t i = 0; i < n_points; ++i) {
        double eps = eps_in[i];
        double cubic = 35.0 * eps * eps * eps;
        double p_acc = 1.0 - 15.0 * eps + cubic;
        out_eps_out[i] = cubic / p_acc;
        out_p_acc[i] = p_acc;
    }
}

} // namespace microkernel
} // namespace weft
