#pragma once
/**
 * WEFT AVX-512 Vectorized Nielsen Complexity Geodesic Velocity Microkernel
 *
 * Evaluates the anisotropic Riemannian metric norm on the Lie algebra su(2^n):
 *   |v|^2 = sum_{alpha in Easy} q_easy * h_alpha^2 + sum_{beta in Hard} p_hard * h_beta^2
 *   cost_rate = sqrt(|v|^2)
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
 * weft_nielsen_complexity_step_avx512:
 * Vectorized evaluation of anisotropic geodesic tangent velocities.
 *
 * @param h_easy       Array of easy Hamiltonian projection norms (1- and 2-qubit components)
 * @param h_hard       Array of hard Hamiltonian projection norms (3-qubit and higher)
 * @param q_easy       Metric weight for easy directions (typically 1.0)
 * @param p_hard       Heavy penalty factor for hard directions (e.g. 100.0)
 * @param out_velocity Output array for Riemannian geodesic velocity dC/dt
 * @param out_kinetic  Output array for Riemannian kinetic energy 0.5 * |v|^2
 * @param n_points     Total number of points (multiple of 8)
 */
WEFT_INLINE void weft_nielsen_complexity_step_avx512(
    const double* __restrict h_easy,
    const double* __restrict h_hard,
    double q_easy,
    double p_hard,
    double* __restrict out_velocity,
    double* __restrict out_kinetic,
    size_t n_points
) {
    const __m512d vq_easy = _mm512_set1_pd(q_easy);
    const __m512d vp_hard = _mm512_set1_pd(p_hard);
    const __m512d vhalf = _mm512_set1_pd(0.5);

    size_t i = 0;
    for (; i + 7 < n_points; i += 8) {
        __m512d vhe = _mm512_loadu_pd(h_easy + i);
        __m512d vhh = _mm512_loadu_pd(h_hard + i);

        // v_sq = q_easy * h_easy^2 + p_hard * h_hard^2
        __m512d ve2 = _mm512_mul_pd(vhe, vhe);
        __m512d vh2 = _mm512_mul_pd(vhh, vhh);

        __m512d v_sq = _mm512_fmadd_pd(vp_hard, vh2, _mm512_mul_pd(vq_easy, ve2));
        __m512d v_vel = _mm512_sqrt_pd(v_sq);
        __m512d v_kin = _mm512_mul_pd(vhalf, v_sq);

        _mm512_storeu_pd(out_velocity + i, v_vel);
        _mm512_storeu_pd(out_kinetic + i, v_kin);
    }

    // Fallback
    for (; i < n_points; ++i) {
        double he = h_easy[i];
        double hh = h_hard[i];
        double v_sq = q_easy * he * he + p_hard * hh * hh;
        out_velocity[i] = std::sqrt(v_sq);
        out_kinetic[i] = 0.5 * v_sq;
    }
}

inline void weft_nielsen_complexity_step_scalar(
    const double* h_easy,
    const double* h_hard,
    double q_easy,
    double p_hard,
    double* out_velocity,
    double* out_kinetic,
    size_t n_points
) {
    for (size_t i = 0; i < n_points; ++i) {
        double he = h_easy[i];
        double hh = h_hard[i];
        double v_sq = q_easy * he * he + p_hard * hh * hh;
        out_velocity[i] = std::sqrt(v_sq);
        out_kinetic[i] = 0.5 * v_sq;
    }
}

} // namespace microkernel
} // namespace weft
