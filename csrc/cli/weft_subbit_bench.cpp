// Micro-benchmark: previous SubbitLinear::gemv (copied here as OldSubbit) vs the current one on random sub-bit weights.
// Build+run: g++ -O3 -std=c++17 -march=native -Icsrc/cli csrc/cli/weft_subbit_bench.cpp -o build/subbit_bench && build/subbit_bench IN OUT RANK PATHS
// Prints both timings and max|diff| (differences are float summation order only).
#include "weft_container.h"
#include <chrono>
#include <random>
#include <cstdio>
using namespace weft_lf;
struct OldSubbit : Linear {
    std::shared_ptr<SubbitEntry> e;
    explicit OldSubbit(std::shared_ptr<SubbitEntry> s) : e(std::move(s)) {}
    int in() const override { return e->in; }
    int out() const override { return e->out; }
    void gemv(const float* x, float* y) const override {
        const int W = e->words, R = W * 32;
        std::vector<float> xg(e->in), z(R), zp(R), zn(R);
        for (int o = 0; o < e->out; ++o) y[o] = e->bias.empty() ? 0.f : e->bias[o];
        for (const PathEntry& p : e->paths) {
            for (int i = 0; i < e->in; ++i) xg[i] = x[i] * p.g[i];
            std::fill(z.begin(), z.end(), 0.f);
            for (int i = 0; i < e->in; ++i) {
                const uint32_t* vb = &p.v[(size_t)i * W]; const float a = xg[i];
                for (int w = 0; w < W; ++w) {
#if defined(__AVX512F__)
                    const __m512 pos = _mm512_set1_ps(a), neg = _mm512_set1_ps(-a);
                    for (int hf = 0; hf < 2; ++hf) {
                        __mmask16 m = (__mmask16)((vb[w] >> (16 * hf)) & 0xFFFF);
                        float* zc = &z[(size_t)w * 32 + 16 * hf];
                        _mm512_storeu_ps(zc, _mm512_add_ps(_mm512_loadu_ps(zc), _mm512_mask_blend_ps(m, neg, pos)));
                    }
#else
                    for (int b = 0; b < 32; ++b) z[(size_t)w * 32 + b] += ((vb[w] >> b) & 1u) ? a : -a;
#endif
                }
            }
            for (int r = 0; r < R; ++r) { float zl = r < e->rank ? z[r] * p.l[r] : 0.f; zp[r] = zl; zn[r] = -zl; }
            for (int o = 0; o < e->out; ++o) {
                const uint32_t* ub = &p.u[(size_t)o * W];
                float s = 0.f;
                for (int w = 0; w < W; ++w) {
#if defined(__AVX512F__)
                    __m512 acc = _mm512_setzero_ps();
                    for (int hf = 0; hf < 2; ++hf) {
                        __mmask16 m = (__mmask16)((ub[w] >> (16 * hf)) & 0xFFFF);
                        acc = _mm512_add_ps(acc, _mm512_mask_blend_ps(m, _mm512_loadu_ps(&zn[(size_t)w * 32 + 16 * hf]), _mm512_loadu_ps(&zp[(size_t)w * 32 + 16 * hf])));
                    }
                    s += _mm512_reduce_add_ps(acc);
#else
                    for (int b = 0; b < 32; ++b) s += ((ub[w] >> b) & 1u) ? zp[(size_t)w * 32 + b] : zn[(size_t)w * 32 + b];
#endif
                }
                y[o] += s * p.h[o];
            }
        }
    }
};

int main(int argc, char** argv) {
    int in = atoi(argv[1]), out = atoi(argv[2]), rank = atoi(argv[3]), paths = atoi(argv[4]);
    std::mt19937 g(1); auto e = std::make_shared<SubbitEntry>(); e->in = in; e->out = out; e->rank = rank; e->words = (rank + 31) / 32;
    int W = e->words; e->paths.resize(paths);
    for (auto& p : e->paths) { p.u.resize((size_t)out * W); p.v.resize((size_t)in * W); for (auto& x : p.u) x = g(); for (auto& x : p.v) x = g();
        std::normal_distribution<float> nd(0, 1); p.h.resize(out); p.l.resize(W * 32); p.g.resize(in); for (auto& x : p.h) x = nd(g) * .1f; for (auto& x : p.l) x = nd(g) * .1f; for (auto& x : p.g) x = nd(g); }
    std::vector<float> x(in), y1(out), y2(out); std::normal_distribution<float> nd(0, 1); for (auto& v : x) v = nd(g);
    SubbitLinear nw(e); OldSubbit od(e);
    auto time = [&](const Linear& L, std::vector<float>& y) { L.gemv(x.data(), y.data()); auto t0 = std::chrono::steady_clock::now(); int n = 0;
        while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2)) { L.gemv(x.data(), y.data()); ++n; }
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / n * 1e3; };
    double to = time(od, y1), tn = time(nw, y2); double md = 0, mx = 0; for (int i = 0; i < out; ++i) { md = std::max(md, (double)std::fabs(y1[i] - y2[i])); mx = std::max(mx, (double)std::fabs(y1[i])); }
    printf("in=%d out=%d rank=%d paths=%d  old %.3f ms  new %.3f ms  speedup %.2fx  max|diff|=%.2e (max|y|=%.2e)\n", in, out, rank, paths, to, tn, to / tn, md, mx);
}
