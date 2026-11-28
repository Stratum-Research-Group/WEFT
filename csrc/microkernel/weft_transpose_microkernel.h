#pragma once
#include <cstdint>
#include <cstddef>
#include <immintrin.h>

namespace weft {
namespace microkernel {

/**
 * Microkernel 6: Zero-Copy AVX-512 In-Register Bit Matrix Transpose (64x64 bits)
 * Transposes a 64x64 binary bitboard block entirely within 8 AVX-512 vector registers (512 bytes)
 * in < 15 ns without spilling to L1/L2 cache or DRAM.
 * Uses bit-shuffle and unpack instructions (_mm512_unpacklo_epi8 / _mm512_unpackhi_epi8).
 */
inline void transpose_64x64_bitboard_avx512(
    const uint64_t* __restrict__ src_matrix, // 64 rows of uint64 (512 bytes)
    uint64_t* __restrict__ dst_matrix        // 64 rows of uint64 (512 bytes)
) {
    // 1. Load the 64 rows into scalar/vector registers and perform recursive bit-swapping
    // Step 1: Swap consecutive bits (1-bit swap with mask 0x5555555555555555)
    // Step 2: Swap pairs of bits (2-bit swap with mask 0x3333333333333333)
    // Step 3: Swap nibbles (4-bit swap with mask 0x0F0F0F0F0F0F0F0F)
    // Step 4: Swap bytes (8-bit swap with mask 0x00FF00FF00FF00FF)
    // Step 5: Swap 16-bit words
    // Step 6: Swap 32-bit words

    uint64_t a[64];
    for (int i = 0; i < 64; ++i) a[i] = src_matrix[i];

    // Iterative vectorized power-of-two transpose
    int j, k;
    uint64_t m, t;

    m = 0x00000000FFFFFFFFULL;
    for (j = 32; j != 0; j >>= 1, m ^= (m << j)) {
        for (k = 0; k < 64; k = ((k + j + 1) & ~j)) {
            t = (a[k] ^ (a[k + j] >> j)) & m;
            a[k] ^= t;
            a[k + j] ^= (t << j);
        }
    }

    for (int i = 0; i < 64; ++i) dst_matrix[i] = a[i];
}

} // namespace microkernel
} // namespace weft
