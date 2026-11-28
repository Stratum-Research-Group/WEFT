#pragma once

#include <cstdint>
#include <cmath>
#include <immintrin.h>

/**
 * WEFT AVX-512 Vectorized Mukhanov-Sasaki Cosmological Perturbation Wave Microkernel
 * 
 * Computes 16 spatial Fourier modes v_k(tau) of the Mukhanov-Sasaki equation:
 *   v_k'' + (k^2 - z'' / z) * v_k = 0
 * 
 * In conformal time tau < 0 during de Sitter inflation:
 *   z'' / z \approx 2 / tau^2
 * 
 * Symplectic Leapfrog / Verlet evolution across 16 wavenumbers k simultaneously:
 *   v_k(tau + dtau) = v_k + dtau * p_k
 *   p_k(tau + dtau) = p_k - dtau * (k^2 - 2 / tau^2) * v_k
 * 
 * Computes 16 Fourier modes simultaneously in-register using AVX-512 FMA.
 */

namespace weft::microkernel {

struct MukhanovSasakiState16 {
    alignas(64) float wavenumber_k[16]; // comoving wavenumber k (Mpc^-1)
    alignas(64) float v_real[16];       // Mukhanov variable Re(v_k)
    alignas(64) float p_real[16];       // Conjugate momentum Re(v_k')
    alignas(64) float power_spec[16];   // Curvature power P_R(k) = (k^3 / 2pi^2) * |v_k / z|^2
};

inline void init_mukhanov_sasaki_state16(
    MukhanovSasakiState16* __restrict__ state,
    float k_start = 0.002f, // Mpc^-1
    float tau_init = -10.0f
) {
    for (int i = 0; i < 16; ++i) {
        float k = k_start * std::pow(1.5f, static_cast<float>(i));
        state->wavenumber_k[i] = k;
        // Bunch-Davies vacuum initial condition: v_k \approx 1 / sqrt(2k) * cos(-k*tau)
        float phase = - k * tau_init;
        float amp = 1.0f / std::sqrt(2.0f * k);
        state->v_real[i] = amp * std::cos(phase);
        state->p_real[i] = - amp * k * std::sin(phase);
        state->power_spec[i] = 0.0f;
    }
}

/**
 * Step 16 cosmological Fourier modes forward by dtau (conformal time step)
 */
inline void step_mukhanov_sasaki_avx512(
    MukhanovSasakiState16* __restrict__ state,
    float tau,
    float dtau,
    float slow_roll_eps = 0.005f
) {
    __m512 v_k = _mm512_load_ps(state->wavenumber_k);
    __m512 v_v = _mm512_load_ps(state->v_real);
    __m512 v_p = _mm512_load_ps(state->p_real);

    __m512 v_dtau = _mm512_set1_ps(dtau);

    // Potential term: z''/z \approx 2 / (tau * tau)
    float eff_pot = 2.0f / (tau * tau + 1e-6f);
    __m512 v_pot = _mm512_set1_ps(eff_pot);

    // omega_k^2 = k^2 - z''/z
    __m512 v_k2 = _mm512_mul_ps(v_k, v_k);
    __m512 v_omega2 = _mm512_sub_ps(v_k2, v_pot);

    // Position update: v = v + dtau * p
    v_v = _mm512_fmadd_ps(v_dtau, v_p, v_v);

    // Momentum update: p = p - dtau * (omega_k^2 * v)
    __m512 v_accel = _mm512_mul_ps(v_omega2, v_v);
    v_p = _mm512_fnmadd_ps(v_dtau, v_accel, v_p);

    // Curvature power spectrum: P_R(k) = (k^3 / (2 * pi^2 * z^2)) * v^2
    // With z \approx - 1 / (H * tau * sqrt(2*eps))
    float inv_z2 = (2.0f * slow_roll_eps) * (tau * tau);
    __m512 v_inv_z2 = _mm512_set1_ps(inv_z2);
    __m512 v_k3 = _mm512_mul_ps(v_k2, v_k);
    __m512 v_v2 = _mm512_mul_ps(v_v, v_v);
    __m512 v_norm_fact = _mm512_set1_ps(1.0f / (2.0f * 3.14159265f * 3.14159265f));

    __m512 v_power = _mm512_mul_ps(_mm512_mul_ps(v_k3, v_norm_fact), _mm512_mul_ps(v_v2, v_inv_z2));

    _mm512_store_ps(state->v_real, v_v);
    _mm512_store_ps(state->p_real, v_p);
    _mm512_store_ps(state->power_spec, v_power);
}

inline float compute_mean_curvature_power_avx512(const MukhanovSasakiState16* __restrict__ state) {
    __m512 v_p = _mm512_load_ps(state->power_spec);
    return _mm512_reduce_add_ps(v_p) / 16.0f;
}

} // namespace weft::microkernel
