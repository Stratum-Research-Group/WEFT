#pragma once

#include <cstdint>
#include <cmath>
#include <immintrin.h>

/**
 * WEFT AVX-512 Vectorized BCS Superconducting Quasiparticle Dispersion Microkernel
 * 
 * Computes 16 electronic momentum states k across the Fermi surface simultaneously:
 * 
 * Equations:
 * 1. Normal state band energy relative to Fermi level:
 *    xi_k = hbar^2 k^2 / (2m) - E_F
 * 2. Temperature-dependent BCS gap:
 *    Delta(T) \approx Delta_0 * tanh(1.74 * sqrt(max(0, T_c / T - 1)))
 * 3. Bogoliubov quasiparticle excitation energy:
 *    E_k = sqrt(xi_k^2 + Delta(T)^2)
 * 4. Coherence amplitudes:
 *    u_k^2 = 0.5 * (1 + xi_k / E_k)
 *    v_k^2 = 0.5 * (1 - xi_k / E_k)  (Cooper pair occupation probability)
 * 
 * Evaluated in-register across 16 momentum states using AVX-512 FMA and rsqrt/sqrt instructions.
 */

namespace weft::microkernel {

struct BCSState16 {
    alignas(64) float xi_k[16];          // Normal electron energy relative to E_F (meV)
    alignas(64) float gap_delta[16];     // Superconducting gap Delta(T) (meV)
    alignas(64) float quasiparticle_E[16];// Bogoliubov excitation energy E_k (meV)
    alignas(64) float pair_prob_v2[16];  // Cooper pair occupation weight v_k^2
};

inline void init_bcs_state16(
    BCSState16* __restrict__ state,
    float energy_width_mev = 5.0f
) {
    for (int i = 0; i < 16; ++i) {
        // Linearly spaced kinetic energies across the Fermi level (-5 meV to +5 meV)
        float xi = ((static_cast<float>(i) - 7.5f) / 7.5f) * energy_width_mev;
        state->xi_k[i] = xi;
        state->gap_delta[i] = 1.5f; // Delta_0 = 1.5 meV (e.g. Niobium)
        state->quasiparticle_E[i] = 0.0f;
        state->pair_prob_v2[i] = 0.0f;
    }
}

/**
 * Compute BCS quasiparticle dispersion and coherence amplitudes using AVX-512
 */
inline void compute_bcs_dispersion_avx512(
    BCSState16* __restrict__ state,
    float temp_ratio_t_tc, // T / T_c in [0, 1]
    float delta_zero_mev   // Delta(0) in meV
) {
    __m512 v_xi = _mm512_load_ps(state->xi_k);

    // Compute temperature-dependent gap Delta(T)
    // Delta(T) = Delta_0 * tanh(1.74 * sqrt(max(0, 1/t - 1)))
    float gap_t = 0.0f;
    if (temp_ratio_t_tc < 0.999f && temp_ratio_t_tc > 0.0f) {
        float arg = 1.74f * std::sqrt((1.0f / temp_ratio_t_tc) - 1.0f);
        gap_t = delta_zero_mev * std::tanh(arg);
    } else if (temp_ratio_t_tc <= 0.0f) {
        gap_t = delta_zero_mev;
    }

    __m512 v_delta = _mm512_set1_ps(gap_t);
    __m512 v_delta2 = _mm512_mul_ps(v_delta, v_delta);

    // E_k^2 = xi_k^2 + Delta^2
    __m512 v_xi2 = _mm512_mul_ps(v_xi, v_xi);
    __m512 v_e2 = _mm512_add_ps(v_xi2, v_delta2);

    // E_k = sqrt(E_k^2)
    __m512 v_e = _mm512_sqrt_ps(v_e2);

    // v_k^2 = 0.5 * (1 - xi_k / E_k)
    __m512 v_one = _mm512_set1_ps(1.0f);
    __m512 v_half = _mm512_set1_ps(0.5f);
    __m512 v_inv_e = _mm512_rcp14_ps(v_e);
    __m512 v_ratio = _mm512_mul_ps(v_xi, v_inv_e);
    __m512 v_vk2 = _mm512_mul_ps(v_half, _mm512_sub_ps(v_one, v_ratio));

    // Clamp v_k^2 into [0, 1]
    v_vk2 = _mm512_max_ps(_mm512_setzero_ps(), _mm512_min_ps(v_one, v_vk2));

    _mm512_store_ps(state->gap_delta, v_delta);
    _mm512_store_ps(state->quasiparticle_E, v_e);
    _mm512_store_ps(state->pair_prob_v2, v_vk2);
}

inline float compute_mean_gap_avx512(const BCSState16* __restrict__ state) {
    __m512 v_g = _mm512_load_ps(state->gap_delta);
    return _mm512_reduce_add_ps(v_g) / 16.0f;
}

} // namespace weft::microkernel
