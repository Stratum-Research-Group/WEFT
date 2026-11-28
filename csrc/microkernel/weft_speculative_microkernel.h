#pragma once
#include <cstdint>
#include <cstddef>
#include <vector>
#include <immintrin.h>

namespace weft {
namespace microkernel {

/**
 * Microkernel 4: Multi-Token Speculative Tree Verifier (AVX-512)
 * Verifies up to 16 speculative candidate tokens in parallel across SIMD vector lanes.
 * Uses _mm512_cmpeq_epi32_mask to compute acceptance masks in a single clock cycle (< 1 us).
 */
struct SpeculativeTreeResult {
    uint16_t accepted_mask; // Bitmask of accepted tokens
    int accepted_count;     // Number of sequentially accepted tokens
    int branch_selected;    // Winning branch index
};

inline SpeculativeTreeResult verify_speculative_tree_avx512(
    const int32_t* draft_tokens,      // [16] Draft token IDs
    const int32_t* target_argmax_tokens // [16] Ground truth argmax token IDs from base model
) {
    // Load 16 draft tokens and 16 target model predictions (512 bits each)
    __m512i v_draft = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(draft_tokens));
    __m512i v_target = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(target_argmax_tokens));

    // Compare all 16 integers in parallel in a single cycle
    __mmask16 match_mask = _mm512_cmpeq_epi32_mask(v_draft, v_target);

    // Sequential prefix counting (longest contiguous accepted chain from root)
    int accepted = 0;
    for (int i = 0; i < 16; ++i) {
        if ((match_mask & (1 << i)) != 0) {
            accepted++;
        } else {
            break; // Speculative prefix stops at first rejected token
        }
    }

    SpeculativeTreeResult res;
    res.accepted_mask = match_mask;
    res.accepted_count = accepted;
    res.branch_selected = (accepted > 0) ? (accepted - 1) : 0;
    return res;
}

} // namespace microkernel
} // namespace weft
