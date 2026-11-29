#pragma once
/**
 * WEFT AVX-512 Vectorized Quantum Battery Superradiant Charging Microkernel
 *
 * Evaluates the non-linear collective charging dynamics of N quantum cells:
 *   E(t) = N * hbar * omega_0 * sin^2(0.5 * Omega_coll * t)
 *   P(t) = dE/dt = 0.5 * N * hbar * omega_0 * Omega_coll * sin(Omega_coll * t)
 *   where Omega_coll = Omega_0 * sqrt(N)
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
 * AVX-512 Vectorized Padé Approximation for sin(x) on [-pi, pi]
 */
WEFT_INLINE __m512d avx512_sin_pade_battery(__m512d x) {
    const __m512d c1 = _mm512_set1_pd(1.0);
    const __m512d c3 = _mm512_set1_pd(-1.66666666666666324348e-01);
    const __m512d c5 = _mm512_set1_pd(8.33333333332248946124e-03);
    const __m512d c7 = _mm512_set1_pd(-1.98412698298579493134e-04);

    __m512d x2 = _mm512_mul_pd(x, x);
    __m512d poly = _mm512_fmadd_pd(c7, x2, c5);
    poly = _mm512_fmadd_pd(poly, x2, c3);
    poly = _mm512_fmadd_pd(poly, x2, c1);
    return _mm512_mul_pd(x, poly);
}

/**
 * weft_quantum_battery_step_avx512:
 * Evaluates stored energy E(t), charging power P(t), and superradiant enhancement across 16 time samples.
 *
 * @param time_arr     Array of time points t_i
 * @param n_cells      Number of battery cells N
 * @param omega_0      Cell base frequency
 * @param rabi_0       Single-cell drive strength
 * @param out_energy   Output stored energy array E_i
 * @param out_power    Output instantaneous charging power array P_i
 * @param n_points     Total number of points (multiple of 8)
 */
WEFT_INLINE void weft_quantum_battery_step_avx512(
    const double* __restrict time_arr,
    double n_cells,
    double omega_0,
    double rabi_0,
    double* __restrict out_energy,
    double* __restrict out_power,
    size_t n_points
) {
    const double omega_coll = rabi_0 * std::sqrt(n_cells);
    const double max_energy = n_cells * omega_0;
    const double peak_power = 0.5 * max_energy * omega_coll;

    const __m512d vomega_coll = _mm512_set1_pd(omega_coll);
    const __m512d vmax_energy = _mm512_set1_pd(max_energy);
    const __m512d vpeak_power = _mm512_set1_pd(peak_power);
    const __m512d vhalf = _mm512_set1_pd(0.5);
    const __m512d vinv_two_pi = _mm512_set1_pd(1.0 / 6.28318530717958647692);
    const __m512d vtwo_pi = _mm512_set1_pd(6.28318530717958647692);

    size_t i = 0;
    for (; i + 7 < n_points; i += 8) {
        __m512d vt = _mm512_loadu_pd(time_arr + i);

        // arg1 = 0.5 * omega_coll * t
        __m512d varg1 = _mm512_mul_pd(_mm512_mul_pd(vhalf, vomega_coll), vt);
        // Range reduction to [-pi, pi]
        __m512d vk1 = _mm512_roundscale_pd(_mm512_mul_pd(varg1, vinv_two_pi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m512d red1 = _mm512_fnmadd_pd(vk1, vtwo_pi, varg1);
        __m512d vsin1 = avx512_sin_pade_battery(red1);
        __m512d venergy = _mm512_mul_pd(vmax_energy, _mm512_mul_pd(vsin1, vsin1));

        // arg2 = omega_coll * t
        __m512d varg2 = _mm512_mul_pd(vomega_coll, vt);
        __m512d vk2 = _mm512_roundscale_pd(_mm512_mul_pd(varg2, vinv_two_pi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m512d red2 = _mm512_fnmadd_pd(vk2, vtwo_pi, varg2);
        __m512d vsin2 = avx512_sin_pade_battery(red2);
        __m512d vpower = _mm512_mul_pd(vpeak_power, vsin2);

        _mm512_storeu_pd(out_energy + i, venergy);
        _mm512_storeu_pd(out_power + i, vpower);
    }

    // Fallback
    for (; i < n_points; ++i) {
        double t = time_arr[i];
        double s1 = std::sin(0.5 * omega_coll * t);
        double s2 = std::sin(omega_coll * t);
        out_energy[i] = max_energy * s1 * s1;
        out_power[i] = peak_power * s2;
    }
}

inline void weft_quantum_battery_step_scalar(
    const double* time_arr,
    double n_cells,
    double omega_0,
    double rabi_0,
    double* out_energy,
    double* out_power,
    size_t n_points
) {
    const double omega_coll = rabi_0 * std::sqrt(n_cells);
    const double max_energy = n_cells * omega_0;
    const double peak_power = 0.5 * max_energy * omega_coll;
    for (size_t i = 0; i < n_points; ++i) {
        double t = time_arr[i];
        double s1 = std::sin(0.5 * omega_coll * t);
        double s2 = std::sin(omega_coll * t);
        out_energy[i] = max_energy * s1 * s1;
        out_power[i] = peak_power * s2;
    }
}

} // namespace microkernel
} // namespace weft
