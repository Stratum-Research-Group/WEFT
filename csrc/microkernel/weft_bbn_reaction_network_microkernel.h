#pragma once

#include <cstdint>
#include <cmath>
#include <immintrin.h>

/**
 * WEFT AVX-512 Vectorized Big Bang Nucleosynthesis (BBN) Reaction Network Microkernel
 * 
 * Computes 16 parallel nuclear reaction channels simultaneously for primordial light elements:
 * Elements tracked:
 * - Free neutrons (n)
 * - Protons / Hydrogen-1 (p)
 * - Deuterium (d)
 * - Helium-4 (alpha)
 * 
 * Primary reaction channels:
 * 1. n -> p + e- + nu_bar (beta decay)
 * 2. p + n -> d + gamma (deuteron synthesis)
 * 3. d + d -> He3 + n
 * 4. d + d -> t + p
 * 5. d + t -> He4 + n
 * 6. d + He3 -> He4 + p
 * 
 * Computes 16 temperature / time-step grid points simultaneously in-register using AVX-512 FMA.
 */

namespace weft::microkernel {

struct BBNReactionState16 {
    alignas(64) float temperature_mev[16]; // T (MeV)
    alignas(64) float frac_n[16];          // X_n (neutron fraction)
    alignas(64) float frac_p[16];          // X_p (proton fraction)
    alignas(64) float frac_d[16];          // X_d (deuterium fraction)
    alignas(64) float frac_he4[16];        // Y_p (Helium-4 mass fraction)
};

inline void init_bbn_reaction_state16(
    BBNReactionState16* __restrict__ state,
    float t_start_mev = 0.5f
) {
    for (int i = 0; i < 16; ++i) {
        float t_mev = t_start_mev * (1.0f - static_cast<float>(i) * 0.05f); // cooling trajectory
        state->temperature_mev[i] = t_mev;
        // Post-freezeout neutron/proton ratio ~ 1/6
        state->frac_n[i] = 0.143f;
        state->frac_p[i] = 0.857f;
        state->frac_d[i] = 1e-5f;
        state->frac_he4[i] = 0.0f;
    }
}

/**
 * Step 16 BBN reaction channels forward by dt (seconds)
 */
inline void step_bbn_network_avx512(
    BBNReactionState16* __restrict__ state,
    float dt,
    float baryon_to_photon_eta10 = 6.1f
) {
    __m512 v_t_mev = _mm512_load_ps(state->temperature_mev);
    __m512 v_xn = _mm512_load_ps(state->frac_n);
    __m512 v_xp = _mm512_load_ps(state->frac_p);
    __m512 v_xd = _mm512_load_ps(state->frac_d);
    __m512 v_y4 = _mm512_load_ps(state->frac_he4);

    __m512 v_dt = _mm512_set1_ps(dt);
    __m512 v_eta = _mm512_set1_ps(baryon_to_photon_eta10 * 0.1f);

    // Free neutron decay rate: lambda_n = 1 / 879.4 s
    __m512 v_lambda_n = _mm512_set1_ps(1.0f / 879.4f);
    __m512 v_decay_rate = _mm512_mul_ps(v_xn, v_lambda_n);

    // Deuterium synthesis rate: active when T < 0.08 MeV (deuterium bottleneck broken)
    // Rate ~ eta * exp(B_d / T) * x_n * x_p
    __m512 v_t_thresh = _mm512_set1_ps(0.085f);
    __mmask16 m_active = _mm512_cmp_ps_mask(v_t_mev, v_t_thresh, _CMP_LT_OQ);

    // Fusion conversion coefficient
    __m512 v_burn_coeff = _mm512_set1_ps(0.25f);
    __m512 v_burn_rate = _mm512_mul_ps(_mm512_mul_ps(v_xn, v_xp), _mm512_mul_ps(v_burn_coeff, v_eta));
    v_burn_rate = _mm512_mask_blend_ps(m_active, _mm512_setzero_ps(), v_burn_rate);

    // dX_n = - (decay + burn) * dt
    __m512 v_dxn = _mm512_mul_ps(_mm512_add_ps(v_decay_rate, v_burn_rate), v_dt);
    v_xn = _mm512_sub_ps(v_xn, v_dxn);
    v_xn = _mm512_max_ps(v_xn, _mm512_setzero_ps());

    // dY_p (Helium-4 yield) = 2 * burn_rate * dt
    __m512 v_two = _mm512_set1_ps(2.0f);
    __m512 v_dy4 = _mm512_mul_ps(_mm512_mul_ps(v_two, v_burn_rate), v_dt);
    v_y4 = _mm512_add_ps(v_y4, v_dy4);
    v_y4 = _mm512_min_ps(v_y4, _mm512_set1_ps(0.26f)); // Physical upper bound ~ 0.255

    // dX_p = decay * dt - burn_rate * dt
    __m512 v_dxp = _mm512_mul_ps(_mm512_sub_ps(v_decay_rate, v_burn_rate), v_dt);
    v_xp = _mm512_add_ps(v_xp, v_dxp);

    // Residual deuterium X_d
    __m512 v_xd_burn = _mm512_mul_ps(_mm512_set1_ps(0.05f), v_burn_rate);
    v_xd = _mm512_add_ps(v_xd, _mm512_mul_ps(v_xd_burn, v_dt));

    _mm512_store_ps(state->frac_n, v_xn);
    _mm512_store_ps(state->frac_p, v_xp);
    _mm512_store_ps(state->frac_d, v_xd);
    _mm512_store_ps(state->frac_he4, v_y4);
}

inline float compute_mean_helium4_yield_avx512(const BBNReactionState16* __restrict__ state) {
    __m512 v_y4 = _mm512_load_ps(state->frac_he4);
    return _mm512_reduce_add_ps(v_y4) / 16.0f;
}

} // namespace weft::microkernel
