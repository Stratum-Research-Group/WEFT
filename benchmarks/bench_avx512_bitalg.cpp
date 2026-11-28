#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <cmath>
#include <iomanip>
#include <omp.h>
#include <immintrin.h>
#include "csrc/avx512/bitalg_subbit_gemv.h"

int main() {
    std::cout << "====================================================================\n";
    std::cout << " WEFT-5 Benchmark: AVX-512 BITALG + VPOPCNTDQ vs AVX-512 VPOPCNTDQ\n";
    std::cout << " Target CPU: AMD Ryzen 5 7600X 6-Core Processor (Zen 4)\n";
    std::cout << " OpenMP Threads: " << omp_get_max_threads() << "\n";
    std::cout << "====================================================================\n\n";

    std::vector<std::pair<int64_t, int64_t>> test_shapes = {
        {4096, 4096},
        {8192, 4096},
        {8192, 8192},
        {16384, 8192}
    };

    std::mt19937_64 rng(42);

    for (const auto& shape : test_shapes) {
        int64_t M = shape.first;
        int64_t K = shape.second;
        int64_t K_u64 = K / 64;

        std::cout << ">>> Sub-Bit Bitboard Shape: M=" << M << ", K=" << K 
                  << " (Bits: " << (M * K) / (8 * 1024) << " KB Bitboard, "
                  << "Equivalent FP32: " << (M * K * 4) / (1024 * 1024) << " MB)\n";

        std::vector<uint64_t> w_bits(M * K_u64);
        std::vector<uint64_t> x_bits(K_u64);
        std::vector<float> y_vpopcnt(M, 0.0f);
        std::vector<float> y_bitalg(M, 0.0f);

        for (size_t i = 0; i < w_bits.size(); ++i) w_bits[i] = rng();
        for (size_t i = 0; i < x_bits.size(); ++i) x_bits[i] = rng();

        // Numerical verification: compare VPOPCNTDQ vs BITALG
        for (int64_t m = 0; m < M; ++m) {
            int64_t res1 = weft5::dot_product_vpopcntdq_avx512(w_bits.data() + m * K_u64, x_bits.data(), K_u64);
            int64_t res2 = weft5::dot_product_bitalg_avx512(w_bits.data() + m * K_u64, x_bits.data(), K_u64);
            if (res1 != res2) {
                std::cerr << "[-] Numerical mismatch at row " << m << ": VPOPCNT=" << res1 << " vs BITALG=" << res2 << "\n";
                return 1;
            }
        }
        std::cout << "    [+] Numerical Verification: PASSED (100% Bit-exact popcount equivalence)\n";

        int iterations = 1000;

        // Warmup
        weft5::gemv_weft5_subbit_avx512(w_bits.data(), x_bits.data(), y_bitalg.data(), M, K_u64, 1.0f, 0.0f);

        // VPOPCNTDQ baseline
        auto t0_vpop = std::chrono::high_resolution_clock::now();
        for (int it = 0; it < iterations; ++it) {
            #pragma omp parallel for schedule(static)
            for (int64_t m = 0; m < M; ++m) {
                int64_t matches = weft5::dot_product_vpopcntdq_avx512(w_bits.data() + m * K_u64, x_bits.data(), K_u64);
                y_vpopcnt[m] = static_cast<float>(2 * matches - K);
            }
        }
        auto t1_vpop = std::chrono::high_resolution_clock::now();
        double dur_vpop_ms = std::chrono::duration<double, std::milli>(t1_vpop - t0_vpop).count() / iterations;

        // BITALG optimized
        auto t0_bitalg = std::chrono::high_resolution_clock::now();
        for (int it = 0; it < iterations; ++it) {
            weft5::gemv_weft5_subbit_avx512(w_bits.data(), x_bits.data(), y_bitalg.data(), M, K_u64, 1.0f, 0.0f);
        }
        auto t1_bitalg = std::chrono::high_resolution_clock::now();
        double dur_bitalg_ms = std::chrono::duration<double, std::milli>(t1_bitalg - t0_bitalg).count() / iterations;

        double ops = 2.0 * static_cast<double>(M) * static_cast<double>(K);
        double gops_vpop = (ops / (dur_vpop_ms * 1e-3)) / 1e9;
        double gops_bitalg = (ops / (dur_bitalg_ms * 1e-3)) / 1e9;
        double speedup = dur_vpop_ms / dur_bitalg_ms;

        std::cout << std::fixed << std::setprecision(2);
        std::cout << "    |-- WEFT-2 VPOPCNTDQ Latency: " << dur_vpop_ms * 1000.0 << " us (" << gops_vpop << " GOPS / Effective)\n";
        std::cout << "    |-- WEFT-5 BITALG Latency:    " << dur_bitalg_ms * 1000.0 << " us (" << gops_bitalg << " GOPS / Effective)\n";
        std::cout << "    \\==> WEFT-5 Speedup:          " << speedup << "x faster (" 
                  << ((1.0 - (dur_bitalg_ms / dur_vpop_ms)) * 100.0) << "% latency reduction)\n\n";
    }

    std::cout << "[DONE] WEFT-5 AVX-512 BITALG benchmark completed successfully.\n";
    return 0;
}
