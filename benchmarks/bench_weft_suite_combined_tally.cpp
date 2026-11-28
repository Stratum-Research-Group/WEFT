#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <numeric>
#include <omp.h>
#include <immintrin.h>

#include "csrc/microkernel/weft_microkernel_specs.h"
#include "csrc/avx512/vnni_gemv.h"
#include "csrc/avx512/bf16_gemv.h"
#include "csrc/avx512/bitalg_subbit_gemv.h"

// Helper conversions for BF16
inline uint16_t float_to_bf16_util(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(float));
    return static_cast<uint16_t>(u >> 16);
}

// -------------------------------------------------------------
// Version Execution Steps (All running identical dimensions M, K)
// -------------------------------------------------------------

// WEFT-1: Baseline FP32 FMA Kernel
void run_weft1_fp32(const float* w, const float* x, float* y, int64_t M, int64_t K) {
    #pragma omp parallel for schedule(static)
    for (int64_t m = 0; m < M; ++m) {
        const float* row = w + m * K;
        __m512 acc = _mm512_setzero_ps();
        int64_t k = 0;
        for (; k + 16 <= K; k += 16) {
            __m512 vw = _mm512_loadu_ps(row + k);
            __m512 vx = _mm512_loadu_ps(x + k);
            acc = _mm512_fmadd_ps(vw, vx, acc);
        }
        float buf[16];
        _mm512_storeu_ps(buf, acc);
        float sum = 0.0f;
        for (int i = 0; i < 16; ++i) sum += buf[i];
        for (; k < K; ++k) sum += row[k] * x[k];
        y[m] = sum;
    }
}

// WEFT-2: Quadword Bitboard VPOPCNTDQ Kernel
void run_weft2_vpopcnt(const uint64_t* w_bits, const uint64_t* x_bits, float* y, int64_t M, int64_t K_u64) {
    #pragma omp parallel for schedule(static)
    for (int64_t m = 0; m < M; ++m) {
        const uint64_t* row = w_bits + m * K_u64;
        int64_t matches = weft5::dot_product_vpopcntdq_avx512(row, x_bits, K_u64);
        y[m] = static_cast<float>(2 * matches - (K_u64 * 64));
    }
}

// WEFT-3: AVX-512 VNNI (vpdpbusd) Kernel
void run_weft3_vnni(const int8_t* w_i8, const uint8_t* x_u8, float* y, int64_t M, int64_t K) {
    weft3::gemv_vnni_avx512(w_i8, x_u8, y, M, K, 1.0f, 1.0f);
}

// WEFT-4: AVX-512 BF16 (vdpbf16ps) Kernel
void run_weft4_bf16(const uint16_t* w_bf16, const uint16_t* x_bf16, float* y, int64_t M, int64_t K) {
    weft4::gemv_bf16_avx512(w_bf16, x_bf16, y, M, K);
}

// WEFT-5: AVX-512 BITALG (byte-level popcount + SAD) Kernel
void run_weft5_bitalg(const uint64_t* w_bits, const uint64_t* x_bits, float* y, int64_t M, int64_t K_u64) {
    weft5::gemv_weft5_subbit_avx512(w_bits, x_bits, y, M, K_u64, 1.0f, 0.0f);
}

// -------------------------------------------------------------
// Combined Tally & Benchmark Runner
// -------------------------------------------------------------

struct VersionResult {
    int version;
    std::string name;
    std::string instruction;
    double latency_us;
    double throughput_gops;
    double speedup_vs_weft1;
    size_t memory_bytes;
};

int main() {
    std::cout << "========================================================================================\n";
    std::cout << " UNIFIED WEFT STANDARDS BENCHMARK: WEFT-1 THROUGH WEFT-5 SIDE-BY-SIDE\n";
    std::cout << " Target CPU: AMD Ryzen 5 7600X (Zen 4, 12 Threads)\n";
    std::cout << " Invariant Execution: Identical Test Steps, Identical Matrix Dimensions, Combined Tally\n";
    std::cout << "========================================================================================\n\n";

    // Standardized Matrix Geometry for Comparative Suite: 4096 x 4096
    const int64_t M = 4096;
    const int64_t K = 4096;
    const int64_t K_u64 = K / 64;
    const int iterations = 500;
    const double total_ops = 2.0 * static_cast<double>(M) * static_cast<double>(K);

    std::cout << "[SPECS] Standard Benchmark Problem Size: M=" << M << ", K=" << K << "\n";
    std::cout << "[SPECS] Nominal Multiply-Accumulate Operations: " << total_ops / 1e6 << " MOPs per iteration\n";
    std::cout << "[SPECS] Iterations per Format: " << iterations << " runs with OpenMP static thread affinity\n\n";

    std::mt19937_64 rng(1337);

    // Buffers for all versions
    std::vector<float> w_fp32(M * K, 0.5f);
    std::vector<float> x_fp32(K, 0.5f);
    std::vector<float> y_out(M, 0.0f);

    std::vector<uint64_t> w_bits(M * K_u64);
    std::vector<uint64_t> x_bits(K_u64);
    for (size_t i = 0; i < w_bits.size(); ++i) w_bits[i] = rng();
    for (size_t i = 0; i < x_bits.size(); ++i) x_bits[i] = rng();

    std::vector<int8_t> w_i8(M * K, 1);
    std::vector<uint8_t> x_u8(K, 2);

    std::vector<uint16_t> w_bf16(M * K);
    std::vector<uint16_t> x_bf16(K);
    for (int64_t i = 0; i < M * K; ++i) w_bf16[i] = float_to_bf16_util(0.5f);
    for (int64_t i = 0; i < K; ++i) x_bf16[i] = float_to_bf16_util(0.5f);

    std::vector<VersionResult> tally;

    // -------------------------------------------------------------
    // Step 1: WEFT-1 (FP32 FMA)
    // -------------------------------------------------------------
    std::cout << ">>> Running Step 1: WEFT-1 (FP32 FMA, _mm512_fmadd_ps)...\n";
    run_weft1_fp32(w_fp32.data(), x_fp32.data(), y_out.data(), M, K); // Warmup
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < iterations; ++it) {
        run_weft1_fp32(w_fp32.data(), x_fp32.data(), y_out.data(), M, K);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double lat1_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iterations;
    double gops1 = (total_ops / (lat1_us * 1e-6)) / 1e9;
    size_t mem1 = M * K * sizeof(float);
    tally.push_back({1, "WEFT-1", "_mm512_fmadd_ps", lat1_us, gops1, 1.0, mem1});
    std::cout << "    [+] WEFT-1 Complete: " << lat1_us << " us (" << gops1 << " GFLOPS, " << mem1 / (1024*1024) << " MB)\n\n";

    // -------------------------------------------------------------
    // Step 2: WEFT-2 (Quadword Bitboard VPOPCNTDQ)
    // -------------------------------------------------------------
    std::cout << ">>> Running Step 2: WEFT-2 (VPOPCNTDQ 64-bit, _mm512_popcnt_epi64)...\n";
    run_weft2_vpopcnt(w_bits.data(), x_bits.data(), y_out.data(), M, K_u64); // Warmup
    t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < iterations; ++it) {
        run_weft2_vpopcnt(w_bits.data(), x_bits.data(), y_out.data(), M, K_u64);
    }
    t1 = std::chrono::high_resolution_clock::now();
    double lat2_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iterations;
    double gops2 = (total_ops / (lat2_us * 1e-6)) / 1e9;
    size_t mem2 = M * K_u64 * sizeof(uint64_t);
    tally.push_back({2, "WEFT-2", "_mm512_popcnt_epi64", lat2_us, gops2, lat1_us / lat2_us, mem2});
    std::cout << "    [+] WEFT-2 Complete: " << lat2_us << " us (" << gops2 << " GOPS, " << mem2 / (1024) << " KB, " 
              << (lat1_us / lat2_us) << "x speedup)\n\n";

    // -------------------------------------------------------------
    // Step 3: WEFT-3 (AVX-512 VNNI)
    // -------------------------------------------------------------
    std::cout << ">>> Running Step 3: WEFT-3 (AVX-512 VNNI, _mm512_dpbusd_epi32)...\n";
    run_weft3_vnni(w_i8.data(), x_u8.data(), y_out.data(), M, K); // Warmup
    t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < iterations; ++it) {
        run_weft3_vnni(w_i8.data(), x_u8.data(), y_out.data(), M, K);
    }
    t1 = std::chrono::high_resolution_clock::now();
    double lat3_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iterations;
    double gops3 = (total_ops / (lat3_us * 1e-6)) / 1e9;
    size_t mem3 = M * K * sizeof(int8_t);
    tally.push_back({3, "WEFT-3", "_mm512_dpbusd_epi32", lat3_us, gops3, lat1_us / lat3_us, mem3});
    std::cout << "    [+] WEFT-3 Complete: " << lat3_us << " us (" << gops3 << " GOPS, " << mem3 / (1024*1024) << " MB, " 
              << (lat1_us / lat3_us) << "x speedup)\n\n";

    // -------------------------------------------------------------
    // Step 4: WEFT-4 (AVX-512 BF16)
    // -------------------------------------------------------------
    std::cout << ">>> Running Step 4: WEFT-4 (AVX-512 BF16, _mm512_dpbf16_ps)...\n";
    run_weft4_bf16(w_bf16.data(), x_bf16.data(), y_out.data(), M, K); // Warmup
    t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < iterations; ++it) {
        run_weft4_bf16(w_bf16.data(), x_bf16.data(), y_out.data(), M, K);
    }
    t1 = std::chrono::high_resolution_clock::now();
    double lat4_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iterations;
    double gops4 = (total_ops / (lat4_us * 1e-6)) / 1e9;
    size_t mem4 = M * K * sizeof(uint16_t);
    tally.push_back({4, "WEFT-4", "_mm512_dpbf16_ps", lat4_us, gops4, lat1_us / lat4_us, mem4});
    std::cout << "    [+] WEFT-4 Complete: " << lat4_us << " us (" << gops4 << " GFLOPS, " << mem4 / (1024*1024) << " MB, " 
              << (lat1_us / lat4_us) << "x speedup)\n\n";

    // -------------------------------------------------------------
    // Step 5: WEFT-5 (AVX-512 BITALG + SAD)
    // -------------------------------------------------------------
    std::cout << ">>> Running Step 5: WEFT-5 (AVX-512 BITALG + SAD, _mm512_popcnt_epi8)...\n";
    run_weft5_bitalg(w_bits.data(), x_bits.data(), y_out.data(), M, K_u64); // Warmup
    t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < iterations; ++it) {
        run_weft5_bitalg(w_bits.data(), x_bits.data(), y_out.data(), M, K_u64);
    }
    t1 = std::chrono::high_resolution_clock::now();
    double lat5_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iterations;
    double gops5 = (total_ops / (lat5_us * 1e-6)) / 1e9;
    size_t mem5 = M * K_u64 * sizeof(uint64_t);
    tally.push_back({5, "WEFT-5", "_mm512_popcnt_epi8", lat5_us, gops5, lat1_us / lat5_us, mem5});
    std::cout << "    [+] WEFT-5 Complete: " << lat5_us << " us (" << gops5 << " GOPS, " << mem5 / (1024) << " KB, " 
              << (lat1_us / lat5_us) << "x speedup)\n\n";

    // -------------------------------------------------------------
    // COMBINED TALLY TABLE
    // -------------------------------------------------------------
    std::cout << "========================================================================================\n";
    std::cout << "                          COMBINED TALLY: WEFT-1 THROUGH WEFT-5                         \n";
    std::cout << "========================================================================================\n";
    std::cout << std::left << std::setw(10) << "Standard"
              << std::setw(24) << "SIMD Instruction"
              << std::setw(14) << "Memory Footprint"
              << std::setw(16) << "Latency (us)"
              << std::setw(18) << "Throughput (GOPS)"
              << std::setw(14) << "Speedup vs W1" << "\n";
    std::cout << "----------------------------------------------------------------------------------------\n";

    for (const auto& r : tally) {
        std::string mem_str;
        if (r.memory_bytes >= 1024 * 1024) {
            mem_str = std::to_string(r.memory_bytes / (1024 * 1024)) + " MB";
        } else {
            mem_str = std::to_string(r.memory_bytes / 1024) + " KB";
        }

        std::cout << std::left << std::setw(10) << r.name
                  << std::setw(24) << r.instruction
                  << std::setw(14) << mem_str
                  << std::fixed << std::setprecision(2)
                  << std::setw(16) << r.latency_us
                  << std::setw(18) << r.throughput_gops
                  << std::setw(14) << (std::to_string(r.speedup_vs_weft1).substr(0, 5) + "x")
                  << "\n";
    }
    std::cout << "========================================================================================\n";
    std::cout << "[DONE] Side-by-side progression and combined tally completed successfully.\n";

    return 0;
}
