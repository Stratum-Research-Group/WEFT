#pragma once

#include <immintrin.h>
#include <cstddef>
#include <cmath>

namespace weft {
namespace microkernel {

/**
 * AVX-512 Vectorized Bernevig-Hughes-Zhang (BHZ) Helical Edge Mode Microkernel.
 * Computes the spatial edge wavefunction envelope psi(y) = exp(-y / xi) * sin(ky * y)
 * and the spin-resolved edge current density J_x(y) = e * v_F * |psi(y)|^2
 * across 16 lateral y-coordinates simultaneously on Zen 4.
 */
inline void bhz_edge_mode_step_avx512(
    const float* __restrict__ y_arr,
    float inv_xi,
    float ky,
    float vf,
    float* __restrict__ psi_out,
    float* __restrict__ jx_out,
    size_t count)
{
    __m512 v_inv_xi = _mm512_set1_ps(inv_xi);
    __m512 v_ky     = _mm512_set1_ps(ky);
    __m512 v_vf     = _mm512_set1_ps(vf);
    __m512 v_zero   = _mm512_setzero_ps();
    __m512 v_one    = _mm512_set1_ps(1.0f);

    size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        __m512 v_y = _mm512_loadu_ps(y_arr + i);

        // Scaled argument: u = y / xi
        __m512 v_u = _mm512_mul_ps(v_y, v_inv_xi);

        // Rapid rational Pade/Taylor approximation for exp(-u) on Zen 4:
        // exp(-u) approx 1 / (1 + u + 0.5*u^2 + 0.166667*u^3) for u >= 0
        __m512 v_u2 = _mm512_mul_ps(v_u, v_u);
        __m512 v_u3 = _mm512_mul_ps(v_u2, v_u);
        __m512 v_c2 = _mm512_set1_ps(0.5f);
        __m512 v_c3 = _mm512_set1_ps(0.16666667f);

        __m512 v_poly = _mm512_add_ps(v_one, v_u);
        v_poly = _mm512_fmadd_ps(v_c2, v_u2, v_poly);
        v_poly = _mm512_fmadd_ps(v_c3, v_u3, v_poly);
        __m512 v_exp = _mm512_rcp14_ps(v_poly);

        // Argument theta = ky * y
        __m512 v_th = _mm512_mul_ps(v_ky, v_y);
        // Taylor sine: sin(th) approx th - th^3/6 + th^5/120
        __m512 v_th2 = _mm512_mul_ps(v_th, v_th);
        __m512 v_th3 = _mm512_mul_ps(v_th2, v_th);
        __m512 v_th5 = _mm512_mul_ps(v_th3, v_th2);
        __m512 v_s1 = _mm512_set1_ps(0.16666667f);
        __m512 v_s2 = _mm512_set1_ps(0.00833333f);

        __m512 v_sin = _mm512_fnmadd_ps(v_s1, v_th3, v_th);
        v_sin = _mm512_fmadd_ps(v_s2, v_th5, v_sin);

        // Wavefunction psi = exp(-y/xi) * sin(ky * y)
        __m512 v_psi = _mm512_mul_ps(v_exp, v_sin);
        _mm512_storeu_ps(psi_out + i, v_psi);

        // Current density Jx = vf * psi^2
        __m512 v_psi2 = _mm512_mul_ps(v_psi, v_psi);
        __m512 v_jx   = _mm512_mul_ps(v_vf, v_psi2);
        _mm512_storeu_ps(jx_out + i, v_jx);
    }

    // Scalar fallback
    for (; i < count; ++i) {
        float y = y_arr[i];
        float env = std::exp(-y * inv_xi);
        float s = std::sin(ky * y);
        float psi = env * s;
        psi_out[i] = psi;
        jx_out[i] = vf * psi * psi;
    }
}

} // namespace microkernel
} // namespace weft
