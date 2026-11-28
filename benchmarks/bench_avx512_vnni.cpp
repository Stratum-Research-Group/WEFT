#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <cmath>
#include <iomanip>
#include <omp.h>
#include <immintrin.h>
#include "csrc/avx512/vnni_gemv.h"

// Reference scalar GEMV
void scalar_gemv(
    const int8_t* matrix_w,
    const uint8_t* vec_x,
    float* out_y,
    int64_t M,
    int64_t K,
    float scale
) {
    #pragma omp parallel for schedule(static)
    for (int64_t m = 0; m < M; ++m) {
        int32_t acc = 0;
        const int8_t* row = matrix_w + m * K;
        for (int64_t k = 0; k < K; ++k) {
            acc += static_cast<int32_t>(vec_x[k]) * static_cast<int32_t>(row[k]);
        }
        out_y[m] = static_cast<float>(acc) * scale;
    }
}

// Baseline AVX-512 FP32 FMA GEMV (unpacks to float and runs _mm512_fmadd_ps)
void fp32_fma_gemv(
    const float* matrix_w,
    const float* vec_x,
    float* out_y,
    int64_t M,
    int64_t K
) {
    #pragma omp parallel for schedule(static)
    for (int64_t m = 0; m < M; ++m) {
        const float* row = matrix_w + m * K;
        __m512 acc = _mm512_setzero_ps();
        int64_t k = 0;
        for (; k + 16 <= K; k += 16) {
            __m512 vw = _mm512_loadu_ps(row + k);
            __m512 vx = _mm512_loadu_ps(vec_x + k);
            acc = _mm512_fmadd_ps(vw, vx, acc);
        }
        float buf[16];
        _mm512_storeu_ps(buf, acc);
        float sum = 0.0f;
        for (int i = 0; i < 16; ++i) sum += buf[i];
        for (; k < K; ++k) sum += row[k] * vec_x[k];
        out_y[m] = sum;
    }
}

int main() {
    std::cout << "====================================================================\n";
    std::cout << " WEFT-3 Benchmark: AVX-512 VNNI (vpdpbusd) vs AVX-512 FP32 FMA\n";
    std::cout << " Target CPU: AMD Ryzen 5 7600X 6-Core Processor (Zen 4)\n";
    std::cout << " OpenMP Threads: " << omp_get_max_threads() << "\n";
    std::cout << "====================================================================\n\n";

    std::vector<std::pair<int64_t, int64_t>> test_shapes = {
        {2048, 2048},
        {4096, 4096},
        {8192, 4096},
        {4096, 8192}
    };

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist_u8(0, 255);
    std::uniform_int_distribution<int> dist_i8(-128, 127);

    for (const auto& shape : test_shapes) {
        int64_t M = shape.first;
        int64_t K = shape.second;

        std::cout << ">>> Matrix Shape: M=" << M << ", K=" << K << " (" 
                  << (M * K * 1) / (1024 * 1024) << " MB INT8, " 
                  << (M * K * 4) / (1024 * 1024) << " MB FP32)\n";

        // Allocate buffers
        std::vector<int8_t> w_i8(M * K);
        std::vector<uint8_t> x_u8(K);
        std::vector<float> y_vnni(M, 0.0f);
        std::vector<float> y_scalar(M, 0.0f);

        std::vector<float> w_fp32(M * K);
        std::vector<float> x_fp32(K);
        std::vector<float> y_fma(M, 0.0f);

        for (int64_t i = 0; i < M * K; ++i) {
            w_i8[i] = static_cast<int8_t>(dist_i8(rng));
            w_fp32[i] = static_cast<float>(w_i8[i]) * 0.05f;
        }
        for (int64_t i = 0; i < K; ++i) {
            x_u8[i] = static_cast<uint8_t>(dist_u8(rng));
            x_fp32[i] = static_cast<float>(x_u8[i]) * 0.05f;
        }

        // Correctness check
        weft3::gemv_vnni_avx512(w_i8.data(), x_u8.data(), y_vnni.data(), M, K, 1.0f, 1.0f);
        scalar_gemv(w_i8.data(), x_u8.data(), y_scalar.data(), M, K, 1.0f);

        float max_err = 0.0f;
        for (int64_t m = 0; m < M; ++m) {
            float diff = std::abs(y_vnni[m] - y_scalar[m]);
            if (diff > max_err) max_err = diff;
        }
        if (max_err > 1e-4f) {
            std::cerr << "[-] Numerical verification failed! Max diff: " << max_err << "\n";
            return 1;
        }
        std::cout << "    [+] Numerical Verification: PASSED (Exact integer equivalence)\n";

        // Benchmark FP32 FMA
        int iterations = (M * K >= 8192 * 4096) ? 50 : 200;
        
        // Warmup
        fp32_fma_gemv(w_fp32.data(), x_fp32.data(), y_fma.data(), M, K);
        weft3::gemv_vnni_avx512(w_i8.data(), x_u8.data(), y_vnni.data(), M, K, 1.0f, 1.0f);

        auto t0_fma = std::chrono::high_resolution_clock::now();
        for (int it = 0; it < iterations; ++it) {
            fp32_fma_gemv(w_fp32.data(), x_fp32.data(), y_fma.data(), M, K);
        }
        auto t1_fma = std::chrono::high_resolution_clock::now();
        double dur_fma_ms = std::chrono::duration<double, std::milli>(t1_fma - t0_fma).count() / iterations;

        auto t0_vnni = std::chrono::high_resolution_clock::now();
        for (int it = 0; it < iterations; ++it) {
            weft3::gemv_vnni_avx512(w_i8.data(), x_u8.data(), y_vnni.data(), M, K, 1.0f, 1.0f);
        }
        auto t1_vnni = std::chrono::high_resolution_clock::now();
        double dur_vnni_ms = std::chrono::duration<double, std::milli>(t1_vnni - t0_vnni).count() / iterations;

        double ops = 2.0 * static_cast<double>(M) * static_cast<double>(K);
        double gflops_fma = (ops / (dur_fma_ms * 1e-3)) / 1e9;
        double gops_vnni = (ops / (dur_vnni_ms * 1e-3)) / 1e9;
        double speedup = dur_fma_ms / dur_vnni_ms;

        std::cout << std::fixed << std::setprecision(2);
        std::cout << "    |-- AVX-512 FP32 FMA Latency: " << dur_fma_ms << " ms (" << gflops_fma << " GFLOPS)\n";
        std::cout << "    |-- WEFT-3 VNNI Latency:      " << dur_vnni_ms << " ms (" << gops_vnni << " GOPS)\n";
        std::cout << "    \\==> WEFT-3 VNNI Speedup:     " << speedup << "x faster (" 
                  << ((1.0 - (dur_vnni_ms / dur_fma_ms)) * 100.0) << "% latency reduction)\n\n";
    }

    std::cout << "[DONE] WEFT-3 AVX-512 VNNI benchmark completed successfully.\n";
    return 0;
}
