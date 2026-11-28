#pragma once

#include <cstdint>
#include <cmath>
#include <immintrin.h>

/**
 * WEFT AVX-512 Vectorized Relativistic Israel-Stewart Hydrodynamics Step Microkernel
 * 
 * Computes 1D relativistic viscous hydrodynamic time step for 16 contiguous fluid cells:
 * 
 * Equations:
 * 1. Proper energy density update:
 *    depsilon/dt = - (epsilon + P) * div_u + pi * sigma
 *    with conformal EoS: P = epsilon / 3, so (epsilon + P) = (4/3) * epsilon
 * 2. Israel-Stewart shear stress relaxation:
 *    dpi/dt = - (1 / tau_pi) * (pi - 2 * eta * sigma)
 *    where eta = (4 / (4 * pi)) * s \approx 0.08 * s (near KSS bound)
 * 
 * Computes 16 fluid cells simultaneously in-register using AVX-512 FMA.
 */

namespace weft::microkernel {

struct RelativisticHydroState16 {
    alignas(64) float energy_density[16]; // epsilon (GeV/fm^3)
    alignas(64) float pressure[16];       // P = epsilon / 3
    alignas(64) float shear_stress[16];   // pi (GeV/fm^3)
    alignas(64) float expansion_rate[16]; // theta = div(u) (1/fm)
};

inline void init_relativistic_hydro_state16(
    RelativisticHydroState16* __restrict__ state,
    float peak_energy = 30.0f
) {
    for (int i = 0; i < 16; ++i) {
        // Gaussian energy density profile across transverse slice
        float r = (static_cast<float>(i) - 7.5f) * 0.5f; // fm
        float eps = peak_energy * std::exp(- (r * r) / (2.0f * 2.5f * 2.5f)) + 0.1f;
        state->energy_density[i] = eps;
        state->pressure[i] = eps / 3.0f;
        state->shear_stress[i] = 0.0f;
        state->expansion_rate[i] = 0.4f / (1.0f + 0.1f * std::abs(r)); // longitudinal Bjorken expansion 1/tau
    }
}

/**
 * Step 16 relativistic fluid cells forward by dt (fm/c)
 */
inline void step_relativistic_hydro_avx512(
    RelativisticHydroState16* __restrict__ state,
    float dt,
    float tau_pi,
    float eta_over_s_factor = 0.08f
) {
    __m512 v_eps = _mm512_load_ps(state->energy_density);
    __m512 v_pi = _mm512_load_ps(state->shear_stress);
    __m512 v_theta = _mm512_load_ps(state->expansion_rate);

    __m512 v_dt = _mm512_set1_ps(dt);
    __m512 v_inv_tau = _mm512_set1_ps(1.0f / tau_pi);
    __m512 v_four_thirds = _mm512_set1_ps(4.0f / 3.0f);
    __m512 v_two = _mm512_set1_ps(2.0f);
    __m512 v_eta_const = _mm512_set1_ps(eta_over_s_factor * 4.0f); // effective shear coupling

    // 1. Enthalpy w = (4/3) * epsilon
    __m512 v_enthalpy = _mm512_mul_ps(v_eps, v_four_thirds);

    // 2. Navier-Stokes target shear: pi_NS = 2 * eta * sigma \approx 2 * (eta_const * eps) * (theta * (2/3))
    __m512 v_sigma = _mm512_mul_ps(v_theta, _mm512_set1_ps(2.0f / 3.0f));
    __m512 v_eta = _mm512_mul_ps(v_eps, v_eta_const);
    __m512 v_pi_ns = _mm512_mul_ps(_mm512_mul_ps(v_two, v_eta), v_sigma);

    // 3. Israel-Stewart relaxation: dpi/dt = - (1/tau_pi) * (pi - pi_ns)
    // pi_new = pi + dt * (pi_ns - pi) / tau_pi
    __m512 v_pi_diff = _mm512_sub_ps(v_pi_ns, v_pi);
    __m512 v_dpi = _mm512_mul_ps(_mm512_mul_ps(v_pi_diff, v_inv_tau), v_dt);
    __m512 v_pi_new = _mm512_add_ps(v_pi, v_dpi);

    // 4. Energy density evolution: depsilon = dt * (- w * theta + pi * sigma)
    __m512 v_work = _mm512_mul_ps(v_enthalpy, v_theta);
    __m512 v_dissipation = _mm512_mul_ps(v_pi, v_sigma);
    __m512 v_deps_rate = _mm512_add_ps(_mm512_sub_ps(_mm512_setzero_ps(), v_work), v_dissipation);
    __m512 v_eps_new = _mm512_add_ps(v_eps, _mm512_mul_ps(v_deps_rate, v_dt));

    // Clamp energy density to positive floor (0.01 GeV/fm^3)
    v_eps_new = _mm512_max_ps(v_eps_new, _mm512_set1_ps(0.01f));

    // Pressure P = eps / 3
    __m512 v_p_new = _mm512_mul_ps(v_eps_new, _mm512_set1_ps(1.0f / 3.0f));

    _mm512_store_ps(state->energy_density, v_eps_new);
    _mm512_store_ps(state->pressure, v_p_new);
    _mm512_store_ps(state->shear_stress, v_pi_new);
}

inline float compute_total_energy_avx512(const RelativisticHydroState16* __restrict__ state) {
    __m512 v_eps = _mm512_load_ps(state->energy_density);
    return _mm512_reduce_add_ps(v_eps);
}

} // namespace weft::microkernel
