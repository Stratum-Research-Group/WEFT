#pragma once

#include <immintrin.h>
#include <cstddef>
#include <cmath>

namespace weft {
namespace microkernel {

/**
 * AVX-512 Vectorized Superfluid Quantized Vortex Velocity & Density Microkernel.
 * Computes azimuthal quantized vortex velocity:
 * v_theta(r) = kappa_0 / (2 * pi * r) = hbar / (m4 * r),
 * and Gross-Pitaevskii core density depletion profile:
 * rho_s(r) / rho_0 = r^2 / (r^2 + 2 * xi^2)
 * across 16 radial points simultaneously on Zen 4.
 */
inline void superfluid_vortex_step_avx512(
    const float* __restrict__ r_arr,
    float kappa_0_over_2pi,
    float xi,
    float rho_0,
    float* __restrict__ v_theta_out,
    float* __restrict__ rho_s_out,
    float* __restrict__ e_kin_density_out,
    size_t count)
{
    float two_xi2 = 2.0f * xi * xi;
    __m512 v_k2pi     = _mm512_set1_ps(kappa_0_over_2pi);
    __m512 v_2xi2     = _mm512_set1_ps(two_xi2);
    __m512 v_rho0     = _mm512_set1_ps(rho_0);
    __m512 v_half     = _mm512_set1_ps(0.5f);
    __m512 v_eps      = _mm512_set1_ps(1e-12f);

    size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        __m512 v_r = _mm512_loadu_ps(r_arr + i);

        // Safe inverse r: 1 / (r + eps)
        __m512 v_inv_r = _mm512_rcp14_ps(_mm512_add_ps(v_r, v_eps));

        // Azimuthal velocity v_theta = (kappa_0 / 2pi) * (1 / r)
        __m512 v_vt = _mm512_mul_ps(v_k2pi, v_inv_r);
        _mm512_storeu_ps(v_theta_out + i, v_vt);

        // r^2
        __m512 v_r2 = _mm512_mul_ps(v_r, v_r);

        // Depletion factor: r^2 / (r^2 + 2 * xi^2)
        __m512 v_denom = _mm512_add_ps(v_r2, v_2xi2);
        __m512 v_inv_denom = _mm512_rcp14_ps(v_denom);
        __m512 v_factor = _mm512_mul_ps(v_r2, v_inv_denom);

        // Superfluid density: rho_s = rho_0 * factor
        __m512 v_rhos = _mm512_mul_ps(v_rho0, v_factor);
        _mm512_storeu_ps(rho_s_out + i, v_rhos);

        // Kinetic energy density: 0.5 * rho_s * v_theta^2
        __m512 v_vt2 = _mm512_mul_ps(v_vt, v_vt);
        __m512 v_ekin = _mm512_mul_ps(v_half, _mm512_mul_ps(v_rhos, v_vt2));
        _mm512_storeu_ps(e_kin_density_out + i, v_ekin);
    }

    // Scalar fallback
    for (; i < count; ++i) {
        float r = r_arr[i];
        float inv_r = (r > 1e-12f) ? (1.0f / r) : 0.0f;
        float vt = kappa_0_over_2pi * inv_r;
        float r2 = r * r;
        float factor = r2 / (r2 + two_xi2);
        float rhos = rho_0 * factor;
        v_theta_out[i] = vt;
        rho_s_out[i] = rhos;
        e_kin_density_out[i] = 0.5f * rhos * vt * vt;
    }
}

} // namespace microkernel
} // namespace weft
