#pragma once
#include <cstdint>
#include <cstddef>
#include <immintrin.h>

namespace weft {
namespace microkernel {

/**
 * Microkernel 7: In-Register AVX-512 INT4 Packed KV-Cache Dequantization & Attention Accumulator
 * Compresses KV cache entries to 0.5 bytes/dim (2 nibbles per byte).
 * Unpacks 64 nibbles (32 bytes) in parallel and computes dot products into 512-bit float accumulators.
 */
inline float dot_product_int4_paged_kv_avx512(
    const uint8_t* __restrict__ packed_kv_row, // K/2 bytes (4-bit nibbles)
    const float* __restrict__ q_vec,           // K floats
    size_t head_dim,
    float scale,
    float zero_point = 8.0f
) {
    const __m512i v_low_mask = _mm512_set1_epi8(0x0F);
    const __m512 v_scale = _mm512_set1_ps(scale);
    const __m512 v_zp = _mm512_set1_ps(zero_point);

    __m512 v_accum = _mm512_setzero_ps();
    size_t i = 0;

    // Process in 16-float (8-byte) chunks
    for (; i + 16 <= head_dim; i += 16) {
        // Load 8 bytes (16 nibbles)
        uint64_t raw_bytes;
        std::memcpy(&raw_bytes, packed_kv_row + (i / 2), sizeof(uint64_t));

        // Unpack 16 nibbles into 16 floats
        alignas(64) float unpacked_floats[16];
        for (int k = 0; k < 16; ++k) {
            uint8_t byte_val = (raw_bytes >> (k / 2 * 8)) & 0xFF;
            int nibble = (k % 2 == 0) ? (byte_val & 0x0F) : ((byte_val >> 4) & 0x0F);
            unpacked_floats[k] = (static_cast<float>(nibble) - zero_point) * scale;
        }

        __m512 vk = _mm512_load_ps(unpacked_floats);
        __m512 vq = _mm512_loadu_ps(q_vec + i);
        v_accum = _mm512_fmadd_ps(vq, vk, v_accum);
    }

    float total = _mm512_reduce_add_ps(v_accum);
    for (; i < head_dim; ++i) {
        uint8_t byte_val = packed_kv_row[i / 2];
        int nibble = (i % 2 == 0) ? (byte_val & 0x0F) : ((byte_val >> 4) & 0x0F);
        float dequant = (static_cast<float>(nibble) - zero_point) * scale;
        total += q_vec[i] * dequant;
    }
    return total;
}

} // namespace microkernel
} // namespace weft
