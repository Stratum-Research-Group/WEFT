#pragma once

#include <immintrin.h>
#include <cstddef>
#include <cmath>

namespace weft {
namespace microkernel {

/**
 * AVX-512 Vectorized Chiral Majorana Edge State Microkernel.
 * Computes chiral Majorana linear energy dispersion E(kx) = v_delta * kx,
 * Fermi-Dirac thermal occupancy f(E) = 1 / (1 + exp(E / k_B T)),
 * and thermal heat flux J_Q across 16 momentum edge modes simultaneously.
 */
inline void chiral_majorana_edge_step_avx512(
    const float* __restrict__ kx_arr,
    float v_delta,
    float inv_kbt,
    float* __restrict__ energy_out,
    float* __restrict__ occ_out,
    float* __restrict__ flux_out,
    size_t count)
{
    __m512 v_vd   = _mm512_set1_ps(v_delta);
    __m512 v_ikbt = _mm512_set1_ps(inv_kbt);
    __m512 v_one  = _mm512_set1_ps(1.0f);
    __m512 v_zero = _mm512_setzero_ps();

    size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        __m512 v_kx = _mm512_loadu_ps(kx_arr + i);

        // Linear chiral dispersion E = v_delta * kx
        __m512 v_e = _mm512_mul_ps(v_vd, v_kx);
        _mm512_storeu_ps(energy_out + i, v_e);

        // Dimensionless argument u = E / (k_B T)
        __m512 v_u = _mm512_mul_ps(v_e, v_ikbt);

        // In-register Pade/Taylor approximation for 1 / (1 + exp(u))
        // For u >= 0: exp(u) approx 1 + u + 0.5 u^2 + 0.166667 u^3
        // Clamped u to [-10, 10]
        __m512 v_u_clamped = _mm512_max_ps(_mm512_set1_ps(-10.0f), _mm512_min_ps(_mm512_set1_ps(10.0f), v_u));
        
        // Fast logistic approximation: f(u) approx 0.5f - 0.25f * u / (1.0f + 0.25f * |u|)
        __m512 v_abs_u = _mm512_abs_ps(v_u_clamped);
        __m512 v_c025 = _mm512_set1_ps(0.25f);
        __m512 v_denom = _mm512_fmadd_ps(v_c025, v_abs_u, v_one);
        __m512 v_rcp = _mm512_rcp14_ps(v_denom);
        __m512 v_lin = _mm512_mul_ps(_mm512_mul_ps(v_c025, v_u_clamped), v_rcp);
        __m512 v_occ = _mm512_sub_ps(_mm512_set1_ps(0.5f), v_lin);

        _mm512_storeu_ps(occ_out + i, v_occ);

        // Thermal energy flux component: J_Q ~ v_delta * E * f(E)
        __m512 v_flux = _mm512_mul_ps(v_vd, _mm512_mul_ps(v_e, v_occ));
        _mm512_storeu_ps(flux_out + i, v_flux);
    }

    // Scalar fallback
    for (; i < count; ++i) {
        float kx = kx_arr[i];
        float e = v_delta * kx;
        energy_out[i] = e;
        float u = e * inv_kbt;
        float occ = 1.0f / (1.0f + std::exp(u));
        occ_out[i] = occ;
        flux_out[i] = v_delta * e * occ;
    }
}

} // namespace microkernel
} // namespace weft
