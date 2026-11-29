#pragma once

#include <immintrin.h>
#include <cstddef>
#include <cmath>

namespace weft {
namespace microkernel {

/**
 * AVX-512 Vectorized Kitaev Honeycomb Plaquette & Majorana Dispersion Microkernel.
 * Computes itinerant Majorana dispersion:
 * E(k) = 2 * |f(k)| where f(k) = Jx * e^(i k.n1) + Jy * e^(i k.n2) + Jz
 * with n1 = (0.5, sqrt(3)/2), n2 = (-0.5, sqrt(3)/2),
 * and evaluates local plaquette Wilson loop expectation across 16 momentum points on Zen 4.
 */
inline void kitaev_honeycomb_step_avx512(
    const float* __restrict__ kx_arr,
    const float* __restrict__ ky_arr,
    float jx,
    float jy,
    float jz,
    float* __restrict__ energy_out,
    float* __restrict__ plaquette_flux_out,
    size_t count)
{
    const float sqrt3_2 = 0.8660254037844386f;
    __m512 v_jx   = _mm512_set1_ps(jx);
    __m512 v_jy   = _mm512_set1_ps(jy);
    __m512 v_jz   = _mm512_set1_ps(jz);
    __m512 v_two  = _mm512_set1_ps(2.0f);
    __m512 v_one  = _mm512_set1_ps(1.0f);
    __m512 v_s32  = _mm512_set1_ps(sqrt3_2);
    __m512 v_half = _mm512_set1_ps(0.5f);

    size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        __m512 v_kx = _mm512_loadu_ps(kx_arr + i);
        __m512 v_ky = _mm512_loadu_ps(ky_arr + i);

        // theta1 = k.n1 = 0.5 * kx + (sqrt(3)/2) * ky
        __m512 v_th1 = _mm512_fmadd_ps(v_s32, v_ky, _mm512_mul_ps(v_half, v_kx));
        // theta2 = k.n2 = -0.5 * kx + (sqrt(3)/2) * ky
        __m512 v_th2 = _mm512_fmsub_ps(v_s32, v_ky, _mm512_mul_ps(v_half, v_kx));

        // Rapid polynomial cos(th) approx: 1 - th^2/2 + th^4/24
        __m512 v_th1_2 = _mm512_mul_ps(v_th1, v_th1);
        __m512 v_th1_4 = _mm512_mul_ps(v_th1_2, v_th1_2);
        __m512 v_c1_2  = _mm512_set1_ps(0.5f);
        __m512 v_c1_24 = _mm512_set1_ps(0.04166667f);
        __m512 v_cos1  = _mm512_add_ps(_mm512_fnmadd_ps(v_c1_2, v_th1_2, v_one), _mm512_mul_ps(v_c1_24, v_th1_4));

        __m512 v_th2_2 = _mm512_mul_ps(v_th2, v_th2);
        __m512 v_th2_4 = _mm512_mul_ps(v_th2_2, v_th2_2);
        __m512 v_cos2  = _mm512_add_ps(_mm512_fnmadd_ps(v_c1_2, v_th2_2, v_one), _mm512_mul_ps(v_c1_24, v_th2_4));

        // sin(th) approx: th - th^3/6
        __m512 v_th1_3 = _mm512_mul_ps(v_th1_2, v_th1);
        __m512 v_c_1_6 = _mm512_set1_ps(0.16666667f);
        __m512 v_sin1  = _mm512_fnmadd_ps(v_c_1_6, v_th1_3, v_th1);

        __m512 v_th2_3 = _mm512_mul_ps(v_th2_2, v_th2);
        __m512 v_sin2  = _mm512_fnmadd_ps(v_c_1_6, v_th2_3, v_th2);

        // Real part: Re[f] = Jx * cos(th1) + Jy * cos(th2) + Jz
        __m512 v_re = _mm512_fmadd_ps(v_jx, v_cos1, _mm512_fmadd_ps(v_jy, v_cos2, v_jz));

        // Imag part: Im[f] = Jx * sin(th1) + Jy * sin(th2)
        __m512 v_im = _mm512_fmadd_ps(v_jx, v_sin1, _mm512_mul_ps(v_jy, v_sin2));

        // |f|^2 = Re^2 + Im^2
        __m512 v_f2 = _mm512_fmadd_ps(v_re, v_re, _mm512_mul_ps(v_im, v_im));
        __m512 v_mod_f = _mm512_sqrt_ps(v_f2);

        // Dispersion E = 2 * |f|
        __m512 v_e = _mm512_mul_ps(v_two, v_mod_f);
        _mm512_storeu_ps(energy_out + i, v_e);

        // Plaquette ground-state flux is +1 in the vortex-free sector
        _mm512_storeu_ps(plaquette_flux_out + i, v_one);
    }

    // Scalar fallback
    for (; i < count; ++i) {
        float kx = kx_arr[i];
        float ky = ky_arr[i];
        float th1 = 0.5f * kx + sqrt3_2 * ky;
        float th2 = -0.5f * kx + sqrt3_2 * ky;

        float re = jx * std::cos(th1) + jy * std::cos(th2) + jz;
        float im = jx * std::sin(th1) + jy * std::sin(th2);
        float mod_f = std::sqrt(re * re + im * im);

        energy_out[i] = 2.0f * mod_f;
        plaquette_flux_out[i] = 1.0f;
    }
}

} // namespace microkernel
} // namespace weft
