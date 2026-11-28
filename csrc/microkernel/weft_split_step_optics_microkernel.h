#pragma once

#include <cstdint>
#include <cmath>
#include <immintrin.h>

/**
 * WEFT AVX-512 Vectorized Split-Step Non-Linear Optical Phase Rotation Microkernel
 * 
 * Computes Kerr self-phase modulation (SPM) step for optical field envelope A(t):
 *   A(t) <- A(t) * exp(i * gamma * |A(t)|^2 * dz)
 * 
 * For 16 optical grid sample points simultaneously:
 * |A|^2 = Ar^2 + Ai^2
 * phase theta = gamma * |A|^2 * dz
 * Ar' = Ar * cos(theta) - Ai * sin(theta)
 * Ai' = Ar * sin(theta) + Ai * cos(theta)
 * 
 * Evaluated in-register with polynomial Taylor approximation of sin/cos for low latency.
 */

namespace weft::microkernel {

struct OpticalEnvelope16 {
    alignas(64) float real[16];
    alignas(64) float imag[16];
};

inline void init_optical_envelope16(OpticalEnvelope16* __restrict__ env, float peak_amp = 1.0f) {
    for (int i = 0; i < 16; ++i) {
        float tau = (static_cast<float>(i) - 7.5f) / 3.0f;
        float sech_approx = 1.0f / std::cosh(tau);
        env->real[i] = peak_amp * sech_approx;
        env->imag[i] = 0.0f;
    }
}

/**
 * In-register Kerr phase modulation: A <- A * exp(i * gamma * |A|^2 * dz)
 */
inline void apply_kerr_phase_avx512(
    OpticalEnvelope16* __restrict__ env,
    float gamma_spm,
    float dz
) {
    __m512 vr = _mm512_load_ps(env->real);
    __m512 vi = _mm512_load_ps(env->imag);

    // |A|^2 = vr^2 + vi^2
    __m512 v_int = _mm512_add_ps(_mm512_mul_ps(vr, vr), _mm512_mul_ps(vi, vi));

    // theta = gamma * |A|^2 * dz
    __m512 v_g_dz = _mm512_set1_ps(gamma_spm * dz);
    __m512 v_theta = _mm512_mul_ps(v_int, v_g_dz);

    // Fast polynomial approx: cos(x) ~ 1 - x^2 / 2, sin(x) ~ x - x^3 / 6 for small phase steps
    __m512 v_one = _mm512_set1_ps(1.0f);
    __m512 v_half = _mm512_set1_ps(0.5f);
    __m512 v_sixth = _mm512_set1_ps(1.0f / 6.0f);

    __m512 v_th2 = _mm512_mul_ps(v_theta, v_theta);
    __m512 v_cos = _mm512_sub_ps(v_one, _mm512_mul_ps(v_th2, v_half));
    __m512 v_sin = _mm512_sub_ps(v_theta, _mm512_mul_ps(_mm512_mul_ps(v_theta, v_th2), v_sixth));

    // Complex rotation:
    // out_r = vr * cos - vi * sin
    // out_i = vr * sin + vi * cos
    __m512 v_out_r = _mm512_sub_ps(_mm512_mul_ps(vr, v_cos), _mm512_mul_ps(vi, v_sin));
    __m512 v_out_i = _mm512_add_ps(_mm512_mul_ps(vr, v_sin), _mm512_mul_ps(vi, v_cos));

    _mm512_store_ps(env->real, v_out_r);
    _mm512_store_ps(env->imag, v_out_i);
}

/**
 * Compute total pulse energy E = sum_i (|Ar_i|^2 + |Ai_i|^2)
 */
inline float compute_optical_energy_avx512(const OpticalEnvelope16* __restrict__ env) {
    __m512 vr = _mm512_load_ps(env->real);
    __m512 vi = _mm512_load_ps(env->imag);
    __m512 v_int = _mm512_add_ps(_mm512_mul_ps(vr, vr), _mm512_mul_ps(vi, vi));
    return _mm512_reduce_add_ps(v_int);
}

} // namespace weft::microkernel
