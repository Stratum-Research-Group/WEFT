#pragma once

#include <immintrin.h>
#include <cstddef>
#include <cmath>

namespace weft {
namespace microkernel {

/**
 * AVX-512 Vectorized 3D Dirac Semimetal Anisotropic Conical Dispersion Microkernel.
 * Computes anisotropic conical energy E(k) = sqrt(v_perp^2 * (kx^2 + ky^2) + v_z^2 * kz^2)
 * and 3D group velocity components (vg_x, vg_y, vg_z) across 16 momentum points in-register on Zen 4.
 */
inline void dirac_semimetal_step_avx512(
    const float* __restrict__ kx_arr,
    const float* __restrict__ ky_arr,
    const float* __restrict__ kz_arr,
    float v_perp,
    float v_z,
    float* __restrict__ energy_out,
    float* __restrict__ vgx_out,
    float* __restrict__ vgy_out,
    float* __restrict__ vgz_out,
    size_t count)
{
    float v_perp2 = v_perp * v_perp;
    float v_z2    = v_z * v_z;

    __m512 v_vp2 = _mm512_set1_ps(v_perp2);
    __m512 v_vz2 = _mm512_set1_ps(v_z2);
    __m512 v_eps = _mm512_set1_ps(1e-12f);

    size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        __m512 v_kx = _mm512_loadu_ps(kx_arr + i);
        __m512 v_ky = _mm512_loadu_ps(ky_arr + i);
        __m512 v_kz = _mm512_loadu_ps(kz_arr + i);

        __m512 v_kx2 = _mm512_mul_ps(v_kx, v_kx);
        __m512 v_ky2 = _mm512_mul_ps(v_ky, v_ky);
        __m512 v_kz2 = _mm512_mul_ps(v_kz, v_kz);

        // Term in-plane: v_perp^2 * (kx^2 + ky^2)
        __m512 v_k_perp2 = _mm512_add_ps(v_kx2, v_ky2);
        __m512 v_e_perp2 = _mm512_mul_ps(v_vp2, v_k_perp2);

        // Term out-of-plane: v_z^2 * kz^2
        __m512 v_e_z2 = _mm512_mul_ps(v_vz2, v_kz2);

        // Total squared energy E^2
        __m512 v_e2 = _mm512_add_ps(v_e_perp2, v_e_z2);
        __m512 v_e  = _mm512_sqrt_ps(v_e2);
        _mm512_storeu_ps(energy_out + i, v_e);

        // Safe inverse energy: 1 / (E + eps)
        __m512 v_inv_e = _mm512_rcp14_ps(_mm512_add_ps(v_e, v_eps));

        // Group velocity vg_i = (v_i^2 * ki) / E
        __m512 v_vgx = _mm512_mul_ps(_mm512_mul_ps(v_vp2, v_kx), v_inv_e);
        __m512 v_vgy = _mm512_mul_ps(_mm512_mul_ps(v_vp2, v_ky), v_inv_e);
        __m512 v_vgz = _mm512_mul_ps(_mm512_mul_ps(v_vz2, v_kz), v_inv_e);

        _mm512_storeu_ps(vgx_out + i, v_vgx);
        _mm512_storeu_ps(vgy_out + i, v_vgy);
        _mm512_storeu_ps(vgz_out + i, v_vgz);
    }

    // Scalar fallback
    for (; i < count; ++i) {
        float kx = kx_arr[i];
        float ky = ky_arr[i];
        float kz = kz_arr[i];
        float e2 = v_perp2 * (kx * kx + ky * ky) + v_z2 * (kz * kz);
        float e = std::sqrt(e2);
        energy_out[i] = e;
        float inv_e = (e > 1e-12f) ? (1.0f / e) : 0.0f;
        vgx_out[i] = v_perp2 * kx * inv_e;
        vgy_out[i] = v_perp2 * ky * inv_e;
        vgz_out[i] = v_z2 * kz * inv_e;
    }
}

} // namespace microkernel
} // namespace weft
