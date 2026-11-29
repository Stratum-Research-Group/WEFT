#pragma once

#include <immintrin.h>
#include <cstddef>
#include <cmath>

namespace weft {
namespace microkernel {

/**
 * AVX-512 Vectorized Gross-Pitaevskii Dark Soliton Microkernel.
 * Computes 1D dark soliton profile:
 * rho(x) = rho0 * [ (v/cs)^2 + (1 - (v/cs)^2) * tanh^2((x - x0)/xi_s) ],
 * and quantum phase jump phi(x) across 16 spatial grid points simultaneously on Zen 4.
 */
inline void gp_dark_soliton_step_avx512(
    const float* __restrict__ x_arr,
    float x0,
    float inv_xi_s,
    float v_over_cs,
    float rho0,
    float* __restrict__ rho_out,
    float* __restrict__ phase_out,
    size_t count)
{
    float v2_cs2 = v_over_cs * v_over_cs;
    float depth = 1.0f - v2_cs2;
    __m512 v_x0      = _mm512_set1_ps(x0);
    __m512 v_inv_xis = _mm512_set1_ps(inv_xi_s);
    __m512 v_v2_cs2  = _mm512_set1_ps(v2_cs2);
    __m512 v_depth   = _mm512_set1_ps(depth);
    __m512 v_rho0    = _mm512_set1_ps(rho0);
    __m512 v_one     = _mm512_set1_ps(1.0f);
    __m512 v_v_cs    = _mm512_set1_ps(v_over_cs);

    size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        __m512 v_x = _mm512_loadu_ps(x_arr + i);

        // Coordinate offset: dx = (x - x0) / xi_s
        __m512 v_dx = _mm512_mul_ps(_mm512_sub_ps(v_x, v_x0), v_inv_xis);

        // Fast rational Pade approximation for tanh(u): u / (1 + 0.333333 u^2 + 0.04 u^4)
        // Clamped u to [-5.0, 5.0]
        __m512 v_u = _mm512_max_ps(_mm512_set1_ps(-5.0f), _mm512_min_ps(_mm512_set1_ps(5.0f), v_dx));
        __m512 v_u2 = _mm512_mul_ps(v_u, v_u);
        __m512 v_u4 = _mm512_mul_ps(v_u2, v_u2);
        __m512 v_c2 = _mm512_set1_ps(0.33333333f);
        __m512 v_c4 = _mm512_set1_ps(0.04f);
        __m512 v_denom = _mm512_fmadd_ps(v_c4, v_u4, _mm512_fmadd_ps(v_c2, v_u2, v_one));
        __m512 v_inv_denom = _mm512_rcp14_ps(v_denom);
        __m512 v_tanh = _mm512_mul_ps(v_u, v_inv_denom);

        // tanh^2
        __m512 v_tanh2 = _mm512_mul_ps(v_tanh, v_tanh);

        // Normalized density factor: (v/cs)^2 + (1 - (v/cs)^2) * tanh^2
        __m512 v_factor = _mm512_fmadd_ps(v_depth, v_tanh2, v_v2_cs2);

        // Local density: rho = rho0 * factor
        __m512 v_rho = _mm512_mul_ps(v_rho0, v_factor);
        _mm512_storeu_ps(rho_out + i, v_rho);

        // Approximate phase jump: phi = atan( (v/cs) / (sqrt(depth) * tanh) )
        // Using linearized phase step around core
        __m512 v_phase = _mm512_mul_ps(v_v_cs, v_tanh);
        _mm512_storeu_ps(phase_out + i, v_phase);
    }

    // Scalar fallback
    for (; i < count; ++i) {
        float dx = (x_arr[i] - x0) * inv_xi_s;
        float th = std::tanh(dx);
        float factor = v2_cs2 + depth * th * th;
        rho_out[i] = rho0 * factor;
        phase_out[i] = v_over_cs * th;
    }
}

} // namespace microkernel
} // namespace weft
