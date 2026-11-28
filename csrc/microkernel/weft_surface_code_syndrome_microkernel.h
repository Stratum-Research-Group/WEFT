#pragma once

#include <cstdint>
#include <cmath>
#include <immintrin.h>

/**
 * WEFT AVX-512 Vectorized Planar Surface Code Syndrome Extraction Microkernel
 * 
 * Simulates 16 parallel distance-3 rotated surface code patches simultaneously:
 * Each patch contains:
 * - 9 physical data qubits (3x3 grid)
 * - 8 stabilizer checks:
 *     4 X-type star checks (bit-flip detection)
 *     4 Z-type plaquette checks (phase-flip detection)
 * 
 * Data qubits are mapped into bits 0..8 of an integer.
 * Stabilizer check masks:
 *   X0: data qubits {0, 1}
 *   X1: data qubits {1, 2, 4, 5}
 *   X2: data qubits {3, 4, 6, 7}
 *   X3: data qubits {7, 8}
 *   Z0: data qubits {0, 3}
 *   Z1: data qubits {1, 2, 3, 4}
 *   Z2: data qubits {4, 5, 7, 8}
 *   Z3: data qubits {5, 8}
 * 
 * Parities extracted in-register using AVX-512 VPOPCNTDQ and bitwise logic.
 */

namespace weft::microkernel {

struct SurfaceCodeState16 {
    alignas(64) uint32_t x_errors[16];    // bitmask of Pauli X errors on 9 data qubits
    alignas(64) uint32_t z_errors[16];    // bitmask of Pauli Z errors on 9 data qubits
    alignas(64) uint32_t x_syndromes[16]; // 4-bit syndrome for X-checks
    alignas(64) uint32_t z_syndromes[16]; // 4-bit syndrome for Z-checks
};

inline void init_surface_code_state16(
    SurfaceCodeState16* __restrict__ state,
    uint32_t seed = 1337
) {
    uint32_t rng = seed;
    for (int i = 0; i < 16; ++i) {
        rng = rng * 1664525u + 1013904223u;
        // Inject 1 or 2 sparse random errors into 9 data qubits
        state->x_errors[i] = (1u << (rng % 9)) | (((rng >> 4) % 10 < 3) ? (1u << ((rng >> 8) % 9)) : 0u);
        rng = rng * 1664525u + 1013904223u;
        state->z_errors[i] = (1u << (rng % 9));
        state->x_syndromes[i] = 0;
        state->z_syndromes[i] = 0;
    }
}

/**
 * Extract 8 stabilizer check syndromes for 16 surface code patches using AVX-512
 */
inline void extract_surface_code_syndromes_avx512(
    SurfaceCodeState16* __restrict__ state
) {
    __m512i vx = _mm512_load_si512((const __m512i*)state->x_errors);
    __m512i vz = _mm512_load_si512((const __m512i*)state->z_errors);

    // Z-syndrome measures X-errors
    // Check masks: Z0={0,3}=0x9, Z1={1,2,3,4}=0x1E, Z2={4,5,7,8}=0x1B0, Z3={5,8}=0x120
    __m512i m_z0 = _mm512_set1_epi32(0x009);
    __m512i m_z1 = _mm512_set1_epi32(0x01E);
    __m512i m_z2 = _mm512_set1_epi32(0x1B0);
    __m512i m_z3 = _mm512_set1_epi32(0x120);

    // X-syndrome measures Z-errors
    // Check masks: X0={0,1}=0x3, X1={1,2,4,5}=0x36, X2={3,4,6,7}=0xD8, X3={7,8}=0x180
    __m512i m_x0 = _mm512_set1_epi32(0x003);
    __m512i m_x1 = _mm512_set1_epi32(0x036);
    __m512i m_x2 = _mm512_set1_epi32(0x0D8);
    __m512i m_x3 = _mm512_set1_epi32(0x180);

    // Compute parity = popcount(errors & mask) & 1
    auto get_parity = [](__m512i v_err, __m512i v_mask) -> __m512i {
        __m512i v_and = _mm512_and_si512(v_err, v_mask);
        __m512i v_pop = _mm512_popcnt_epi32(v_and);
        return _mm512_and_si512(v_pop, _mm512_set1_epi32(1));
    };

    // Z syndromes (measuring vx)
    __m512i syn_z0 = get_parity(vx, m_z0);
    __m512i syn_z1 = _mm512_slli_epi32(get_parity(vx, m_z1), 1);
    __m512i syn_z2 = _mm512_slli_epi32(get_parity(vx, m_z2), 2);
    __m512i syn_z3 = _mm512_slli_epi32(get_parity(vx, m_z3), 3);
    __m512i syn_z = _mm512_or_si512(_mm512_or_si512(syn_z0, syn_z1), _mm512_or_si512(syn_z2, syn_z3));

    // X syndromes (measuring vz)
    __m512i syn_x0 = get_parity(vz, m_x0);
    __m512i syn_x1 = _mm512_slli_epi32(get_parity(vz, m_x1), 1);
    __m512i syn_x2 = _mm512_slli_epi32(get_parity(vz, m_x2), 2);
    __m512i syn_x3 = _mm512_slli_epi32(get_parity(vz, m_x3), 3);
    __m512i syn_x = _mm512_or_si512(_mm512_or_si512(syn_x0, syn_x1), _mm512_or_si512(syn_x2, syn_x3));

    _mm512_store_si512((__m512i*)state->x_syndromes, syn_x);
    _mm512_store_si512((__m512i*)state->z_syndromes, syn_z);
}

inline uint32_t compute_total_defects_avx512(const SurfaceCodeState16* __restrict__ state) {
    __m512i sx = _mm512_load_si512((const __m512i*)state->x_syndromes);
    __m512i sz = _mm512_load_si512((const __m512i*)state->z_syndromes);
    __m512i px = _mm512_popcnt_epi32(sx);
    __m512i pz = _mm512_popcnt_epi32(sz);
    __m512i p_tot = _mm512_add_epi32(px, pz);
    return _mm512_reduce_add_epi32(p_tot);
}

} // namespace weft::microkernel
