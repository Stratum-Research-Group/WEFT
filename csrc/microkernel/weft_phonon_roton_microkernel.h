#pragma once

#include <immintrin.h>
#include <cstddef>
#include <cmath>

namespace weft {
namespace microkernel {

/**
 * AVX-512 Vectorized Bogoliubov Phonon-Roton Dispersion Microkernel.
 * Computes non-monotonic Landau-Feynman energy dispersion:
 * epsilon(p) = delta + (p - p0)^2 / (2 * mu_eff),
 * group velocity vg(p) = d(epsilon) / dp = (p - p0) / mu_eff,
 * and phase velocity v_ph(p) = epsilon(p) / p across 16 momentum points on Zen 4.
 */
inline void phonon_roton_step_avx512(
    const float* __restrict__ p_arr,
    float delta,
    float p0,
    float inv_2mu,
    float inv_mu,
    float* __restrict__ energy_out,
    float* __restrict__ v_group_out,
    float* __restrict__ v_phase_out,
    size_t count)
{
    __m512 v_delta  = _mm512_set1_ps(delta);
    __m512 v_p0     = _mm512_set1_ps(p0);
    __m512 v_inv2mu = _mm512_set1_ps(inv_2mu);
    __m512 v_invmu  = _mm512_set1_ps(inv_mu);
    __m512 v_eps    = _mm512_set1_ps(1e-12f);

    size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        __m512 v_p = _mm512_loadu_ps(p_arr + i);

        // dp = p - p0
        __m512 v_dp = _mm512_sub_ps(v_p, v_p0);
        __m512 v_dp2 = _mm512_mul_ps(v_dp, v_dp);

        // Roton energy: epsilon(p) = delta + (p - p0)^2 / (2 * mu)
        __m512 v_e = _mm512_fmadd_ps(v_dp2, v_inv2mu, v_delta);
        _mm512_storeu_ps(energy_out + i, v_e);

        // Group velocity: v_group = (p - p0) / mu
        __m512 v_vg = _mm512_mul_ps(v_dp, v_invmu);
        _mm512_storeu_ps(v_group_out + i, v_vg);

        // Safe inverse p: 1 / (p + eps)
        __m512 v_inv_p = _mm512_rcp14_ps(_mm512_add_ps(v_p, v_eps));

        // Phase velocity: v_phase = epsilon / p
        __m512 v_vph = _mm512_mul_ps(v_e, v_inv_p);
        _mm512_storeu_ps(v_phase_out + i, v_vph);
    }

    // Scalar fallback
    for (; i < count; ++i) {
        float p = p_arr[i];
        float dp = p - p0;
        float e = delta + dp * dp * inv_2mu;
        energy_out[i] = e;
        v_group_out[i] = dp * inv_mu;
        v_phase_out[i] = (p > 1e-12f) ? (e / p) : 0.0f;
    }
}

} // namespace microkernel
} // namespace weft
