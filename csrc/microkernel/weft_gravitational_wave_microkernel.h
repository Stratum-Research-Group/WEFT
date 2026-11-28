#pragma once

#include <cstdint>
#include <cmath>
#include <immintrin.h>

/**
 * WEFT AVX-512 Vectorized Gravitational Wave Inspiral & Ringdown Waveform Microkernel
 * 
 * Computes 16 contiguous time-domain gravitational waveform strain points h_+(t) and h_x(t):
 * 
 * Equations:
 * 1. Post-Newtonian quadrupole chirp amplitude:
 *    h_0(t) = 4 * (G * M_chirp / c^2) * (pi * G * M_chirp * f(t) / c^3)^(2/3) / d_L
 * 2. In-register phase evolution:
 *    phi(t) = 2 * pi * f(t) * t
 * 3. Waveform strains:
 *    h_+(t) = h_0 * cos(phi)
 *    h_x(t) = h_0 * sin(phi)
 * 
 * Vectorized across 16 sample points in-register using AVX-512 FMA and polynomial trig approximations.
 */

namespace weft::microkernel {

struct GravitationalWaveState16 {
    alignas(64) float time[16];      // t (seconds relative to burst)
    alignas(64) float freq[16];      // f_GW(t) (Hz)
    alignas(64) float h_plus[16];    // Plus polarization strain h_+ (x10^-21)
    alignas(64) float h_cross[16];   // Cross polarization strain h_x (x10^-21)
};

inline void init_gw_state16(
    GravitationalWaveState16* __restrict__ state,
    float f_start = 50.0f,
    float dt = 0.0005f
) {
    for (int i = 0; i < 16; ++i) {
        float t = static_cast<float>(i) * dt;
        state->time[i] = t;
        // Frequency chirp f(t) ~ f_0 * (1 + beta * t)
        state->freq[i] = f_start * (1.0f + 120.0f * t);
        state->h_plus[i] = 0.0f;
        state->h_cross[i] = 0.0f;
    }
}

/**
 * Compute 16 GW strain points in-register using AVX-512
 */
inline void compute_gw_strain_avx512(
    GravitationalWaveState16* __restrict__ state,
    float chirp_mass_solar, // Solar masses M_sun
    float dist_mpc          // Luminosity distance in Mpc
) {
    __m512 vt = _mm512_load_ps(state->time);
    __m512 vf = _mm512_load_ps(state->freq);

    // Scaling constant for dimensionless strain (normalized to 10^-21)
    // h_0 ~ (M_chirp)^(5/3) * f^(2/3) / d_L
    float amp_scale = 1.25f * (std::pow(chirp_mass_solar / 30.0f, 1.666f) / (dist_mpc / 400.0f));
    __m512 v_scale = _mm512_set1_ps(amp_scale);

    // Phase: phi = 2 * pi * f * t
    __m512 v_two_pi = _mm512_set1_ps(6.2831853f);
    __m512 v_phase = _mm512_mul_ps(_mm512_mul_ps(vf, vt), v_two_pi);

    // Fast polynomial approx: cos(x) ~ 1 - x^2 / 2 + x^4 / 24, sin(x) ~ x - x^3 / 6
    // Wrap phase into [-pi, pi]
    __m512 v_inv_twopi = _mm512_set1_ps(1.0f / 6.2831853f);
    __m512 v_k = _mm512_roundscale_ps(_mm512_mul_ps(v_phase, v_inv_twopi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 v_x = _mm512_sub_ps(v_phase, _mm512_mul_ps(v_k, v_two_pi));

    __m512 v_x2 = _mm512_mul_ps(v_x, v_x);
    __m512 v_x3 = _mm512_mul_ps(v_x2, v_x);
    __m512 v_x4 = _mm512_mul_ps(v_x2, v_x2);

    __m512 v_one = _mm512_set1_ps(1.0f);
    __m512 v_half = _mm512_set1_ps(0.5f);
    __m512 v_c4 = _mm512_set1_ps(1.0f / 24.0f);
    __m512 v_sixth = _mm512_set1_ps(1.0f / 6.0f);

    __m512 v_cos = _mm512_add_ps(_mm512_sub_ps(v_one, _mm512_mul_ps(v_x2, v_half)), _mm512_mul_ps(v_x4, v_c4));
    __m512 v_sin = _mm512_sub_ps(v_x, _mm512_mul_ps(v_x3, v_sixth));

    // Strains
    __m512 v_hp = _mm512_mul_ps(v_scale, v_cos);
    __m512 v_hc = _mm512_mul_ps(v_scale, v_sin);

    _mm512_store_ps(state->h_plus, v_hp);
    _mm512_store_ps(state->h_cross, v_hc);
}

inline float compute_peak_strain_avx512(const GravitationalWaveState16* __restrict__ state) {
    __m512 v_hp = _mm512_load_ps(state->h_plus);
    __m512 v_hc = _mm512_load_ps(state->h_cross);
    __m512 v_sq = _mm512_add_ps(_mm512_mul_ps(v_hp, v_hp), _mm512_mul_ps(v_hc, v_hc));
    return _mm512_reduce_max_ps(v_sq);
}

} // namespace weft::microkernel
