#pragma once

#include <immintrin.h>
#include <cstddef>
#include <cmath>

namespace weft {
namespace microkernel {

/**
 * AVX-512 Vectorized Magnetic Skyrmion Emergent Gauge Field & THE Microkernel.
 * Computes 2D radial skyrmion profile:
 * theta(r) = 2 * atan(exp(-r / R_sk)),
 * emergent magnetic field B_eff^z(r) = (hbar / 2e) * (1 / r) * sin(theta) * (dtheta / dr),
 * and transverse electron Hall velocity across 16 radial points simultaneously on Zen 4.
 */
inline void magnetic_skyrmion_step_avx512(
    const float* __restrict__ r_arr,
    float inv_r_sk,
    float hbar_over_2e,
    float hall_mobility,
    float* __restrict__ b_eff_out,
    float* __restrict__ mz_out,
    float* __restrict__ v_hall_out,
    size_t count)
{
    __m512 v_inv_rsk = _mm512_set1_ps(inv_r_sk);
    __m512 v_h2e     = _mm512_set1_ps(hbar_over_2e);
    __m512 v_mob     = _mm512_set1_ps(hall_mobility);
    __m512 v_one     = _mm512_set1_ps(1.0f);
    __m512 v_two     = _mm512_set1_ps(2.0f);
    __m512 v_eps     = _mm512_set1_ps(1e-12f);

    size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        __m512 v_r = _mm512_loadu_ps(r_arr + i);

        // Scaled coordinate u = r / R_sk
        __m512 v_u = _mm512_mul_ps(v_r, v_inv_rsk);

        // Pade rational approximation for exp(-u): 1 / (1 + u + 0.5 u^2 + 0.166667 u^3)
        __m512 v_u2 = _mm512_mul_ps(v_u, v_u);
        __m512 v_u3 = _mm512_mul_ps(v_u2, v_u);
        __m512 v_c2 = _mm512_set1_ps(0.5f);
        __m512 v_c3 = _mm512_set1_ps(0.16666667f);
        __m512 v_poly = _mm512_fmadd_ps(v_c3, v_u3, _mm512_fmadd_ps(v_c2, v_u2, _mm512_add_ps(v_one, v_u)));
        __m512 v_exp = _mm512_rcp14_ps(v_poly);

        // theta = 2 * atan(exp(-u)) -> for small/moderate args:
        // Using identity: cos(theta) = cos(2 atan x) = (1 - x^2) / (1 + x^2)
        // sin(theta) = sin(2 atan x) = 2x / (1 + x^2) where x = exp(-u)
        __m512 v_x  = v_exp;
        __m512 v_x2 = _mm512_mul_ps(v_x, v_x);
        __m512 v_denom = _mm512_add_ps(v_one, v_x2);
        __m512 v_inv_denom = _mm512_rcp14_ps(v_denom);

        // mz = cos(theta) = (1 - x^2) / (1 + x^2)
        __m512 v_mz = _mm512_mul_ps(_mm512_sub_ps(v_one, v_x2), v_inv_denom);
        _mm512_storeu_ps(mz_out + i, v_mz);

        // sin(theta) = 2x / (1 + x^2)
        __m512 v_sin = _mm512_mul_ps(_mm512_mul_ps(v_two, v_x), v_inv_denom);

        // dtheta / dr = - (2 / R_sk) * (x / (1 + x^2)) = - (1 / R_sk) * sin(theta)
        __m512 v_dtheta_dr = _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(-1.0f), v_inv_rsk), v_sin);

        // B_eff^z = - (hbar / 2e) * (1 / r) * sin(theta) * (dtheta / dr)
        // With minus sign from topological chirality:
        __m512 v_inv_r = _mm512_rcp14_ps(_mm512_add_ps(v_r, v_eps));
        __m512 v_beff = _mm512_mul_ps(v_h2e, _mm512_mul_ps(v_inv_r, _mm512_mul_ps(v_sin, _mm512_abs_ps(v_dtheta_dr))));
        _mm512_storeu_ps(b_eff_out + i, v_beff);

        // Transverse electron Hall deflection velocity: v_H = mu * B_eff^z
        __m512 v_vh = _mm512_mul_ps(v_mob, v_beff);
        _mm512_storeu_ps(v_hall_out + i, v_vh);
    }

    // Scalar fallback
    for (; i < count; ++i) {
        float r = r_arr[i];
        float u = r * inv_r_sk;
        float x = std::exp(-u);
        float denom = 1.0f + x * x;
        float mz = (1.0f - x * x) / denom;
        float s = 2.0f * x / denom;
        float dtheta_dr = -inv_r_sk * s;
        float beff = (r > 1e-12f) ? (hbar_over_2e * (1.0f / r) * s * std::abs(dtheta_dr)) : 0.0f;
        
        mz_out[i] = mz;
        b_eff_out[i] = beff;
        v_hall_out[i] = hall_mobility * beff;
    }
}

} // namespace microkernel
} // namespace weft
