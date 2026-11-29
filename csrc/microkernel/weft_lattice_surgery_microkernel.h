#pragma once
/**
 * WEFT AVX-512 Vectorized Surface Code Lattice Surgery Merge/Split Microkernel
 *
 * Evaluates the multi-qubit joint boundary parity syndrome:
 *   S_merge = prod_{k=1}^d Z_{1, k} * Z_{2, k}
 * across an array of 16 lattice surgery junctions in parallel.
 *
 * Optimized for x86-64 Zen 4 / Sapphire Rapids using AVX-512F / AVX-512BITALG.
 */

#include <immintrin.h>
#include <cstdint>
#include <cstddef>

#if defined(__GNUC__) || defined(__clang__)
#define WEFT_INLINE inline __attribute__((always_inline))
#else
#define WEFT_INLINE inline
#endif

namespace weft {
namespace microkernel {

/**
 * weft_lattice_surgery_step_avx512:
 * Evaluates joint boundary parity and verifies anyonic charge conservation across 16 junctions.
 *
 * @param patch1_boundary  Array of boundary physical Z measurement bitmasks for patch 1
 * @param patch2_boundary  Array of boundary physical Z measurement bitmasks for patch 2
 * @param d_mask           Mask selecting the d active boundary qubits
 * @param out_joint_parity Output array for joint logical parity (0 or 1)
 * @param out_anyon_flag   Output array flagging anyonic charge imbalance (0 or 1)
 * @param n_junctions      Total number of junctions (multiple of 16)
 */
WEFT_INLINE void weft_lattice_surgery_step_avx512(
    const uint32_t* __restrict patch1_boundary,
    const uint32_t* __restrict patch2_boundary,
    uint32_t d_mask,
    uint32_t* __restrict out_joint_parity,
    uint32_t* __restrict out_anyon_flag,
    size_t n_junctions
) {
    const __m512i vdmask = _mm512_set1_epi32((int)d_mask);
    const __m512i vone = _mm512_set1_epi32(1);

    size_t i = 0;
    for (; i + 15 < n_junctions; i += 16) {
        __m512i vp1 = _mm512_loadu_si512((const void*)(patch1_boundary + i));
        __m512i vp2 = _mm512_loadu_si512((const void*)(patch2_boundary + i));

        // Combined parity: p1 XOR p2 masked by active boundary qubits
        __m512i vxor = _mm512_and_si512(_mm512_xor_si512(vp1, vp2), vdmask);

        // Vectorized popcount
        __m512i vpop = _mm512_popcnt_epi32(vxor);

        // Joint parity = popcount & 1
        __m512i vparity = _mm512_and_si512(vpop, vone);

        // Anyon flag = popcount > 0 (any non-trivial boundary syndrome)
        __mmask16 non_zero_mask = _mm512_cmpgt_epi32_mask(vpop, _mm512_setzero_si512());
        __m512i vanyon = _mm512_mask_blend_epi32(non_zero_mask, _mm512_setzero_si512(), vone);

        _mm512_storeu_si512((void*)(out_joint_parity + i), vparity);
        _mm512_storeu_si512((void*)(out_anyon_flag + i), vanyon);
    }

    // Fallback
    for (; i < n_junctions; ++i) {
        uint32_t comb = (patch1_boundary[i] ^ patch2_boundary[i]) & d_mask;
        int count = __builtin_popcount(comb);
        out_joint_parity[i] = (uint32_t)(count & 1);
        out_anyon_flag[i] = (count > 0) ? 1 : 0;
    }
}

inline void weft_lattice_surgery_step_scalar(
    const uint32_t* patch1_boundary,
    const uint32_t* patch2_boundary,
    uint32_t d_mask,
    uint32_t* out_joint_parity,
    uint32_t* out_anyon_flag,
    size_t n_junctions
) {
    for (size_t i = 0; i < n_junctions; ++i) {
        uint32_t comb = (patch1_boundary[i] ^ patch2_boundary[i]) & d_mask;
        int count = __builtin_popcount(comb);
        out_joint_parity[i] = (uint32_t)(count & 1);
        out_anyon_flag[i] = (count > 0) ? 1 : 0;
    }
}

} // namespace microkernel
} // namespace weft
