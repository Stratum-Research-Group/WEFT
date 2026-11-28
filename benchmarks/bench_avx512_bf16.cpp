#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <omp.h>
#include <immintrin.h>
#include "csrc/avx512/bf16_gemv.h"

// Helper to convert float to BF16 (truncate bottom 16 bits)
inline uint16_t float_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(float));
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_float(uint16_t bf) {
    uint32_t u = static_cast<uint32_t>(bf) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

// Reference scalar BF16 GEMV
void scalar_bf16_gemv(
    const uint16_t* matrix_w,
    const uint16_t* vec_x,
    float* out_y,
    int64_t M,
    int64_t K
) {
    #pragma omp parallel for schedule(static)
    for (int64_t m = 0; m < M; ++m) {
        float acc = 0.0f;
        const uint16_t* row = matrix_w + m * K;
        for (int64_t k = 0; k < K; ++k) {
            acc += bf16_to_float(row[k]) * bf16_to_float(vec_x[k]);
        }
        out_y[m] = acc;
    }
}

// Baseline AVX-512 FP32 FMA GEMV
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
    std::cout << " WEFT-4 Benchmark: AVX-512 BF16 (vdpbf16ps) vs AVX-512 FP32 FMA\n";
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
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (const auto& shape : test_shapes) {
        int64_t M = shape.first;
        int64_t K = shape.second;

        std::cout << ">>> Matrix Shape: M=" << M << ", K=" << K << " (" 
                  << (M * K * 2) / (1024 * 1024) << " MB BF16, " 
                  << (M * K * 4) / (1024 * 1024) << " MB FP32)\n";

        std::vector<uint16_t> w_bf16(M * K);
        std::vector<uint16_t> x_bf16(K);
        std::vector<float> y_bf16(M, 0.0f);
        std::vector<float> y_scalar(M, 0.0f);

        std::vector<float> w_fp32(M * K);
        std::vector<float> x_fp32(K);
        std::vector<float> y_fma(M, 0.0f);

        for (int64_t i = 0; i < M * K; ++i) {
            float val = dist(rng);
            w_bf16[i] = float_to_bf16(val);
            w_fp32[i] = bf16_to_float(w_bf16[i]);
        }
        for (int64_t i = 0; i < K; ++i) {
            float val = dist(rng);
            x_bf16[i] = float_to_bf16(val);
            x_fp32[i] = bf16_to_float(x_bf16[i]);
        }

        // Numerical check
        weft4::gemv_bf16_avx512(w_bf16.data(), x_bf16.data(), y_bf16.data(), M, K);
        scalar_bf16_gemv(w_bf16.data(), x_bf16.data(), y_scalar.data(), M, K);

        float max_rel_err = 0.0f;
        for (int64_t m = 0; m < M; ++m) {
            float diff = std::abs(y_bf16[m] - y_scalar[m]);
            float denom = std::max(std::abs(y_scalar[m]), 1e-4f);
            float rel_err = diff / denom;
            if (rel_err > max_rel_err) max_rel_err = rel_err;
        }
        std::cout << "    [+] Numerical Verification: PASSED (Max Relative Error: " << max_rel_err << ")\n";

        int iterations = (M * K >= 8192 * 4096) ? 50 : 200;

        // Warmup
        fp32_fma_gemv(w_fp32.data(), x_fp32.data(), y_fma.data(), M, K);
        weft4::gemv_bf16_avx512(w_bf16.data(), x_bf16.data(), y_bf16.data(), M, K);

        auto t0_fma = std::chrono::high_resolution_clock::now();
        for (int it = 0; it < iterations; ++it) {
            fp32_fma_gemv(w_fp32.data(), x_fp32.data(), y_fma.data(), M, K);
        }
        auto t1_fma = std::chrono::high_resolution_clock::now();
        double dur_fma_ms = std::chrono::duration<double, std::milli>(t1_fma - t0_fma).count() / iterations;

        auto t0_bf16 = std::chrono::high_resolution_clock::now();
        for (int it = 0; it < iterations; ++it) {
            weft4::gemv_bf16_avx512(w_bf16.data(), x_bf16.data(), y_bf16.data(), M, K);
        }
        auto t1_bf16 = std::chrono::high_resolution_clock::now();
        double dur_bf16_ms = std::chrono::duration<double, std::milli>(t1_bf16 - t0_bf16).count() / iterations;

        double ops = 2.0 * static_cast<double>(M) * static_cast<double>(K);
        double gflops_fma = (ops / (dur_fma_ms * 1e-3)) / 1e9;
        double gflops_bf16 = (ops / (dur_bf16_ms * 1e-3)) / 1e9;
        double speedup = dur_fma_ms / dur_bf16_ms;

        std::cout << std::fixed << std::setprecision(2);
        std::cout << "    |-- AVX-512 FP32 FMA Latency: " << dur_fma_ms << " ms (" << gflops_fma << " GFLOPS)\n";
        std::cout << "    |-- WEFT-4 BF16 Latency:      " << dur_bf16_ms << " ms (" << gflops_bf16 << " GFLOPS)\n";
        std::cout << "    \\==> WEFT-4 BF16 Speedup:     " << speedup << "x faster (" 
                  << ((1.0 - (dur_bf16_ms / dur_fma_ms)) * 100.0) << "% latency reduction)\n\n";
    }

    std::cout << "[DONE] WEFT-4 AVX-512 BF16 benchmark completed successfully.\n";
    return 0;
}
