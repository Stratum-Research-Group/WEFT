#pragma once

#include <immintrin.h>
#include <cstddef>
#include <cmath>

namespace weft {
namespace microkernel {

/**
 * AVX-512 Vectorized Helical Dirac Surface State Microkernel.
 * Computes energy dispersion E(k) = v_F * sqrt(kx^2 + ky^2) and spin-momentum
 * locked polarization expectations <Sx> = -sin(theta), <Sy> = cos(theta)
 * across 16 k-space surface points simultaneously.
 */
inline void helical_dirac_surface_step_avx512(
    const float* __restrict__ kx_arr,
    const float* __restrict__ ky_arr,
    float vf,
    float* __restrict__ energy_out,
    float* __restrict__ sx_out,
    float* __restrict__ sy_out,
    size_t count)
{
    __m512 v_vf = _mm512_set1_ps(vf);
    __m512 v_zero = _mm512_setzero_ps();
    __m512 v_eps = _mm512_set1_ps(1e-12f);

    size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        __m512 v_kx = _mm512_loadu_ps(kx_arr + i);
        __m512 v_ky = _mm512_loadu_ps(ky_arr + i);

        __m512 v_kx2 = _mm512_mul_ps(v_kx, v_kx);
        __m512 v_ky2 = _mm512_mul_ps(v_ky, v_ky);
        __m512 v_k2  = _mm512_add_ps(v_kx2, v_ky2);

        // |k| = sqrt(kx^2 + ky^2)
        __m512 v_k   = _mm512_sqrt_ps(v_k2);

        // Energy E = v_F * |k|
        __m512 v_e   = _mm512_mul_ps(v_vf, v_k);
        _mm512_storeu_ps(energy_out + i, v_e);

        // Safe inverse magnitude: 1 / (|k| + eps)
        __m512 v_inv_k = _mm512_rcp14_ps(_mm512_add_ps(v_k, v_eps));

        // Spin-momentum locking: <Sx> = -ky / |k|, <Sy> = kx / |k|
        __m512 v_sx = _mm512_sub_ps(v_zero, _mm512_mul_ps(v_ky, v_inv_k));
        __m512 v_sy = _mm512_mul_ps(v_kx, v_inv_k);

        _mm512_storeu_ps(sx_out + i, v_sx);
        _mm512_storeu_ps(sy_out + i, v_sy);
    }

    // Scalar fallback
    for (; i < count; ++i) {
        float kx = kx_arr[i];
        float ky = ky_arr[i];
        float k = std::sqrt(kx * kx + ky * ky);
        energy_out[i] = vf * k;
        float inv_k = (k > 1e-12f) ? (1.0f / k) : 0.0f;
        sx_out[i] = -ky * inv_k;
        sy_out[i] = kx * inv_k;
    }
}

} // namespace microkernel
} // namespace weft
