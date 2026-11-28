#pragma once

#include <cstdint>
#include <cstddef>
#include <cstring>

namespace weft {
namespace microkernel {

/**
 * WEFT Microkernel Container Binary Standard
 * Versions:
 *   - WEFT-1: Baseline Unquantized / Scalar (Magic: b"WEFTMOD\x01")
 *   - WEFT-2: Quadword Bitboard VPOPCNTDQ (Magic: b"WEFTMOD\x02")
 *   - WEFT-3: AVX-512 VNNI (Magic: b"WEFTMOD\x03")
 *   - WEFT-4: AVX-512 BF16 (Magic: b"WEFTMOD\x04")
 *   - WEFT-5: AVX-512 BITALG + Byte-SAD (Magic: b"WEFTMOD\x05")
 *
 * Microkernel Execution Invariant:
 * 64-byte aligned header, zero-allocation page faults, zero runtime transpose.
 */

#pragma pack(push, 1)

// Unified 64-byte container file header
struct WeftContainerHeader {
    char magic[8];             // "WEFTMOD\x01" through "WEFTMOD\x05"
    uint16_t version_major;    // 1..5
    uint16_t version_minor;    // 0
    uint32_t payload_offset;   // Byte offset where data begins (must be 64-byte aligned)
    uint32_t meta_len;         // Length of architecture JSON
    uint32_t num_layers;       // Total transformer blocks
    uint32_t hidden_size;      // Model dimension (d_model)
    uint32_t vocab_size;       // Tokenizer vocab size
    uint32_t flags;            // Feature flags (VNNI, BF16, BITALG, SHM_RING)
    uint64_t total_params;     // Nominal parameter count
    uint64_t checksum;         // CRC64 / xxHash
    uint8_t  reserved[12];     // Alignment padding to exactly 64 bytes
};
static_assert(sizeof(WeftContainerHeader) == 64, "WeftContainerHeader must be exactly 64 bytes");

// Microkernel Layer Tensor Descriptor (64 bytes each, contiguous table)
struct WeftLayerDescriptor {
    char tensor_name[32];      // Null-terminated name (e.g. "layers.0.mlp.down_proj")
    uint32_t rows;             // Output dimension M
    uint32_t cols;             // Input dimension K
    uint32_t rank;             // Low-rank factorization rank r (if applicable)
    uint32_t format_id;        // 1=FP32, 2=VPOPCNT64, 3=INT8_VNNI, 4=BF16, 5=BITALG_BYTE
    uint64_t data_offset;      // Byte offset relative to file start (64-byte aligned)
    uint64_t size_bytes;       // Total payload bytes
};
static_assert(sizeof(WeftLayerDescriptor) == 64, "WeftLayerDescriptor must be exactly 64 bytes");

#pragma pack(pop)

// Feature Flags
constexpr uint32_t WEFT_FLAG_SCALAR_FP32  = 0x0001;
constexpr uint32_t WEFT_FLAG_AVX512_VPOP  = 0x0002;
constexpr uint32_t WEFT_FLAG_AVX512_VNNI  = 0x0004;
constexpr uint32_t WEFT_FLAG_AVX512_BF16  = 0x0008;
constexpr uint32_t WEFT_FLAG_AVX512_BITALG= 0x0010;
constexpr uint32_t WEFT_FLAG_SHM_RING_IPC = 0x0100;

// Version Magic Sentinels
inline const char* get_magic_for_version(int version) {
    switch (version) {
        case 1: return "WEFTMOD\x01";
        case 2: return "WEFTMOD\x02";
        case 3: return "WEFTMOD\x03";
        case 4: return "WEFTMOD\x04";
        case 5: return "WEFTMOD\x05";
        default: return "WEFTMOD\x00";
    }
}

} // namespace microkernel
} // namespace weft
