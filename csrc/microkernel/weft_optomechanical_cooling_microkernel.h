#pragma once
/**
 * WEFT AVX-512 Optomechanical Cavity Squeezing & Dynamical Backaction Microkernel
 *
 * Evaluates the optical spring frequency shift delta_omega_m and optomechanical
 * damping Gamma_opt across an array of drive laser detunings Delta:
 *
 *   D_plus = (Delta + omega_m)^2 + (kappa / 2)^2
 *   D_minus = (Delta - omega_m)^2 + (kappa / 2)^2
 *   Gamma_opt = g^2 * [kappa / D_plus - kappa / D_minus]
 *   delta_omega_m = g^2 * [(Delta + omega_m) / D_plus + (Delta - omega_m) / D_minus]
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
 * weft_optomechanical_cooling_step_avx512:
 * Vectorized evaluation of dynamical backaction damping and optical spring shift.
 *
 * @param detuning     Array of drive detunings Delta_i
 * @param omega_m      Mechanical resonance frequency
 * @param kappa        Cavity photon decay rate
 * @param g            Multi-photon enhanced optomechanical coupling rate
 * @param out_gamma    Output optomechanical damping rate array Gamma_opt
 * @param out_spring   Output optical spring frequency shift array delta_omega_m
 * @param n_points     Total number of points (multiple of 8)
 */
WEFT_INLINE void weft_optomechanical_cooling_step_avx512(
    const double* __restrict detuning,
    double omega_m,
    double kappa,
    double g,
    double* __restrict out_gamma,
    double* __restrict out_spring,
    size_t n_points
) {
    const __m512d vomega_m = _mm512_set1_pd(omega_m);
    const __m512d vkappa = _mm512_set1_pd(kappa);
    const __m512d vg2 = _mm512_set1_pd(g * g);
    const double half_kappa = 0.5 * kappa;
    const __m512d vhalf_kappa2 = _mm512_set1_pd(half_kappa * half_kappa);

    size_t i = 0;
    for (; i + 7 < n_points; i += 8) {
        __m512d vdelta = _mm512_loadu_pd(detuning + i);

        // Delta + omega_m
        __m512d vdp = _mm512_add_pd(vdelta, vomega_m);
        // Delta - omega_m
        __m512d vdm = _mm512_sub_pd(vdelta, vomega_m);

        // Denominators
        __m512d vden_p = _mm512_fmadd_pd(vdp, vdp, vhalf_kappa2);
        __m512d vden_m = _mm512_fmadd_pd(vdm, vdm, vhalf_kappa2);

        // Gamma_opt = g^2 * kappa * (1 / D_plus - 1 / D_minus)
        __m512d vinv_dp = _mm512_div_pd(vkappa, vden_p);
        __m512d vinv_dm = _mm512_div_pd(vkappa, vden_m);
        __m512d vgamma = _mm512_mul_pd(vg2, _mm512_sub_pd(vinv_dp, vinv_dm));

        // delta_omega_m = g^2 * (vdp / D_plus + vdm / D_minus)
        __m512d vsp_p = _mm512_div_pd(vdp, vden_p);
        __m512d vsp_m = _mm512_div_pd(vdm, vden_m);
        __m512d vspring = _mm512_mul_pd(vg2, _mm512_add_pd(vsp_p, vsp_m));

        _mm512_storeu_pd(out_gamma + i, vgamma);
        _mm512_storeu_pd(out_spring + i, vspring);
    }

    // Scalar fallback
    for (; i < n_points; ++i) {
        double d = detuning[i];
        double dp = d + omega_m;
        double dm = d - omega_m;
        double den_p = dp * dp + half_kappa * half_kappa;
        double den_m = dm * dm + half_kappa * half_kappa;
        out_gamma[i] = g * g * (kappa / den_p - kappa / den_m);
        out_spring[i] = g * g * (dp / den_p + dm / den_m);
    }
}

inline void weft_optomechanical_cooling_step_scalar(
    const double* detuning,
    double omega_m,
    double kappa,
    double g,
    double* out_gamma,
    double* out_spring,
    size_t n_points
) {
    const double half_kappa = 0.5 * kappa;
    for (size_t i = 0; i < n_points; ++i) {
        double d = detuning[i];
        double dp = d + omega_m;
        double dm = d - omega_m;
        double den_p = dp * dp + half_kappa * half_kappa;
        double den_m = dm * dm + half_kappa * half_kappa;
        out_gamma[i] = g * g * (kappa / den_p - kappa / den_m);
        out_spring[i] = g * g * (dp / den_p + dm / den_m);
    }
}

} // namespace microkernel
} // namespace weft
