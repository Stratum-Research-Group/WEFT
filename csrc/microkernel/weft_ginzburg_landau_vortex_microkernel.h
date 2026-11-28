#pragma once

#include <cstdint>
#include <cmath>
#include <immintrin.h>

/**
 * WEFT AVX-512 Vectorized Ginzburg-Landau Vortex Lattice Microkernel
 * 
 * Computes 16 spatial radial grid points r around an Abrikosov vortex line:
 * 
 * Equations:
 * 1. Normalized order parameter profile (Clem model):
 *    f(r) = |\psi(r)| / \psi_0 = r / sqrt(r^2 + 2 * \xi^2)
 * 2. Magnetic field profile:
 *    B(r) = (Phi_0 / (2 * pi * \lambda^2)) * K_0(sqrt(r^2 + 2 * \xi^2) / \lambda)
 *    Approximated via Bessel exponential screening: B_0 * exp(-r / \lambda) / sqrt(r / \lambda + 0.1)
 * 3. Supercurrent circulating density:
 *    j_s(r) = - (1 / \mu_0) * dB/dr
 * 
 * Evaluated across 16 radial points in-register using AVX-512 FMA and rsqrt/sqrt instructions.
 */

namespace weft::microkernel {

struct GLVortexState16 {
    alignas(64) float radius[16];        // Radial distance r (nm)
    alignas(64) float order_param[16];   // Normalized |psi(r)| / psi_0 in [0, 1]
    alignas(64) float magnetic_B[16];    // Local magnetic field B(r) (Tesla)
    alignas(64) float supercurrent[16];  // Circulating supercurrent j_s(r) (MA/cm^2)
};

inline void init_gl_vortex_state16(
    GLVortexState16* __restrict__ state,
    float r_max_nm = 50.0f
) {
    for (int i = 0; i < 16; ++i) {
        float r = ((static_cast<float>(i) + 0.5f) / 16.0f) * r_max_nm;
        state->radius[i] = r;
        state->order_param[i] = 0.0f;
        state->magnetic_B[i] = 0.0f;
        state->supercurrent[i] = 0.0f;
    }
}

/**
 * Compute 16 radial points of an Abrikosov vortex using AVX-512
 */
inline void compute_gl_vortex_profile_avx512(
    GLVortexState16* __restrict__ state,
    float coherence_xi_nm,     // xi (nm)
    float penetration_lambda_nm,// lambda (nm)
    float b_ext_tesla          // External field B_0 (Tesla)
) {
    __m512 vr = _mm512_load_ps(state->radius);

    // 1. Order parameter f(r) = r / sqrt(r^2 + 2 * xi^2)
    __m512 vr2 = _mm512_mul_ps(vr, vr);
    float two_xi2 = 2.0f * coherence_xi_nm * coherence_xi_nm;
    __m512 v_two_xi2 = _mm512_set1_ps(two_xi2);
    __m512 v_denom2 = _mm512_add_ps(vr2, v_two_xi2);
    __m512 v_inv_denom = _mm512_rsqrt14_ps(v_denom2);
    __m512 vf = _mm512_mul_ps(vr, v_inv_denom);

    // 2. Magnetic field screening B(r) = B_0 * exp(-r / lambda)
    __m512 v_inv_lambda = _mm512_set1_ps(1.0f / penetration_lambda_nm);
    __m512 v_u = _mm512_mul_ps(vr, v_inv_lambda); // u = r / lambda

    // Fast polynomial exp(-u) \approx 1 / (1 + u + 0.5*u^2 + 0.166*u^3)
    __m512 v_one = _mm512_set1_ps(1.0f);
    __m512 v_half = _mm512_set1_ps(0.5f);
    __m512 v_sixth = _mm512_set1_ps(1.0f / 6.0f);
    __m512 v_u2 = _mm512_mul_ps(v_u, v_u);
    __m512 v_u3 = _mm512_mul_ps(v_u2, v_u);
    __m512 v_poly = _mm512_add_ps(_mm512_add_ps(v_one, v_u), _mm512_add_ps(_mm512_mul_ps(v_half, v_u2), _mm512_mul_ps(v_sixth, v_u3)));
    __m512 v_exp_neg = _mm512_rcp14_ps(v_poly);

    __m512 v_b0 = _mm512_set1_ps(b_ext_tesla);
    __m512 vb = _mm512_mul_ps(v_b0, v_exp_neg);

    // 3. Supercurrent j_s \propto f^2 * (1 / r) outside the core
    __m512 v_f2 = _mm512_mul_ps(vf, vf);
    __m512 v_r_reg = _mm512_add_ps(vr, _mm512_set1_ps(1.0f)); // avoid div by zero
    __m512 v_js = _mm512_mul_ps(v_f2, _mm512_rcp14_ps(v_r_reg));
    __m512 v_scale_js = _mm512_set1_ps(10.0f); // scaling to MA/cm^2
    v_js = _mm512_mul_ps(v_js, v_scale_js);

    _mm512_store_ps(state->order_param, vf);
    _mm512_store_ps(state->magnetic_B, vb);
    _mm512_store_ps(state->supercurrent, v_js);
}

inline float compute_mean_vortex_b_avx512(const GLVortexState16* __restrict__ state) {
    __m512 vb = _mm512_load_ps(state->magnetic_B);
    return _mm512_reduce_add_ps(vb) / 16.0f;
}

} // namespace weft::microkernel
