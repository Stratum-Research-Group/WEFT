// WEFT O11 option B, step 1: C++ per-layer transformer forward (reference + AVX-512 gemv).
// Mirrors weft/serve_any.py exactly: RMSNorm (optional Gemma 1+w), q/k norm, RoPE (rotate-half),
// causal GQA with KV cache, SwiGLU/GeGLU, optional Gemma four-norm layout, tied lm_head.
// Linear weights sit behind the Linear interface so the sub-bit kernels can replace DenseLinear
// in the next step once this loop is verified against the Python dumps.
// Gemma2 sliding-window attention and attention/final logit soft-capping are implemented (step 7).
// Gemma3 text (per-layer local/global rope base, linear rope scaling on global layers) is implemented in step 13.
// Not implemented: MoE/MLA, per-layer inputs (Gemma3n/4).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace weft_lf {

struct Config {
    int hidden = 0, heads = 0, kv_heads = 0, head_dim = 0, layers = 0, vocab = 0;
    double rope_theta = 10000.0, eps = 1e-6, norm_offset = 0.0, embed_scale = 1.0, attn_scale = 0.0;
    bool gelu = false;
    int sliding_window = 0;                 // Gemma2/3: window for layers flagged sliding (0 = none)
    double attn_softcap = 0.0, final_softcap = 0.0;  // tanh soft-caps (0 = off)
};

struct Linear {  // y[out] = W[out,in] * x[in]
    virtual ~Linear() = default;
    virtual int in() const = 0;
    virtual int out() const = 0;
    virtual void gemv(const float* x, float* y) const = 0;
};

struct DenseLinear : Linear {
    int n_in, n_out;
    std::vector<float> w;  // row-major [out,in]
    std::vector<float> bias;  // optional [out] (Qwen2 q/k/v); empty = none
    DenseLinear(int o, int i, std::vector<float> data) : n_in(i), n_out(o), w(std::move(data)) {
        if ((int64_t)w.size() != (int64_t)o * i) throw std::runtime_error("DenseLinear size mismatch");
    }
    int in() const override { return n_in; }
    int out() const override { return n_out; }
    void gemv(const float* x, float* y) const override {
        for (int o = 0; o < n_out; ++o) {
            const float* row = &w[(size_t)o * n_in];
            int i = 0;
#if defined(__AVX512F__)
            __m512 acc = _mm512_setzero_ps();
            for (; i + 16 <= n_in; i += 16)
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(row + i), _mm512_loadu_ps(x + i), acc);
            float s = _mm512_reduce_add_ps(acc);
#else
            float s = 0.f;
#endif
            for (; i < n_in; ++i) s += row[i] * x[i];
            y[o] = s + (bias.empty() ? 0.f : bias[o]);
        }
    }
};

struct LayerWeights {
    std::unique_ptr<Linear> q, k, v, o, gate, up, down;
    bool sliding = false;
    double rope_theta = 0.0, rope_pos_scale = 1.0;  // per-layer override (Gemma3 local/global rope); 0 = use Config::rope_theta
    std::vector<float> input_ln, post_attn_ln, pre_ff_ln, post_ff_ln, q_norm, k_norm;  // empty = absent
};

struct Model {
    Config cfg;
    std::vector<float> embed;          // [vocab, hidden] when dense float16/32
    std::vector<uint8_t> embed_i4;     // packed int4 [vocab * hidden / 2]
    std::vector<int8_t> embed_i8;      // packed int8 [vocab * hidden]
    std::vector<float> embed_scales;   // [vocab] per-row scale for embed_i4/embed_i8
    std::vector<LayerWeights> layers;
    std::vector<float> final_norm;     // empty = absent
    std::unique_ptr<Linear> lm_head;   // null = tied to embed

    inline float embed_at(int row, int col) const {
        const int H = cfg.hidden;
        if (!embed.empty()) return embed[(size_t)row * H + col];
        if (!embed_i4.empty()) {
            size_t idx = (size_t)row * H + col;
            uint8_t byte = embed_i4[idx / 2];
            int8_t q = (idx % 2 == 0) ? (int8_t)(byte & 0x0Fu) : (int8_t)((byte >> 4) & 0x0Fu);
            if (q >= 8) q -= 16;
            return (float)q * embed_scales[(size_t)row];
        }
        return (float)embed_i8[(size_t)row * H + col] * embed_scales[(size_t)row];
    }
};

struct KVCache {  // per layer: rows of kv_heads*head_dim floats, one row per cached position
    std::vector<std::vector<float>> k, v;
    int len = 0;
};

using Matrix = std::vector<float>;  // [seq, cols] row-major
using Dump = std::function<void(const std::string&, const Matrix&, int rows, int cols)>;

inline void rms_norm(const float* x, const std::vector<float>& w, const Config& c, float* out, int n) {
    double ss = 0;
    for (int i = 0; i < n; ++i) ss += (double)x[i] * x[i];
    float r = 1.0f / std::sqrt((float)(ss / n) + (float)c.eps);
    for (int i = 0; i < n; ++i) out[i] = w.empty() ? x[i] : x[i] * r * (w[i] + (float)c.norm_offset);
}

inline void rms_norm_head(float* x, const std::vector<float>& w, const Config& c, int n) {
    std::vector<float> t(x, x + n);
    rms_norm(t.data(), w, c, x, n);
}

inline void rope(float* x, int heads, int hd, double pos, double theta) {
    int half = hd / 2;
    for (int h = 0; h < heads; ++h) {
        float* p = x + (size_t)h * hd;
        for (int i = 0; i < half; ++i) {
            double ang = pos * std::pow(theta, -2.0 * i / hd);
            float cs = (float)std::cos(ang), sn = (float)std::sin(ang);
            float x1 = p[i], x2 = p[i + half];
            p[i] = x1 * cs - x2 * sn;
            p[i + half] = x2 * cs + x1 * sn;
        }
    }
}

inline float act(float x, bool gelu) {
    if (gelu) return 0.5f * x * (1.f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
    return x / (1.f + std::exp(-x));
}

// Runs `ids` (new tokens only) through all layers, appending to `cache`. Returns logits [n, vocab].
// If dump is set it receives: embed, layer{l}.attn, layer{l}.out, final_norm, logits (same names as the Python trace).
inline Matrix forward(const Model& m, const std::vector<int>& ids, KVCache& cache, const Dump& dump = nullptr) {
    const Config& c = m.cfg;
    const int n = (int)ids.size(), H = c.hidden, hd = c.head_dim, nh = c.heads, nkv = c.kv_heads;
    const int qd = nh * hd, kd = nkv * hd, rep = nh / nkv;
    if (nh % nkv) throw std::runtime_error("heads not divisible by kv_heads");
    if ((int)cache.k.size() != c.layers) { cache.k.assign(c.layers, {}); cache.v.assign(c.layers, {}); cache.len = 0; }
    const int past = cache.len;
    const float scale = c.attn_scale > 0 ? (float)c.attn_scale : 1.0f / std::sqrt((float)hd);

    Matrix h((size_t)n * H);
    for (int t = 0; t < n; ++t) {
        if (ids[t] < 0 || ids[t] >= c.vocab) throw std::runtime_error("token id out of range");
        for (int i = 0; i < H; ++i) h[(size_t)t * H + i] = m.embed_at(ids[t], i) * (float)c.embed_scale;
    }
    if (dump) dump("embed", h, n, H);

    std::vector<float> xn(H), q(qd), k(kd), v(kd), ao(qd), o(H), tmp(H);
    for (int l = 0; l < c.layers; ++l) {
        const LayerWeights& L = m.layers[l];
        const bool four = !L.pre_ff_ln.empty();
        auto& ck = cache.k[l]; auto& cv = cache.v[l];
        Matrix res = h;
        for (int t = 0; t < n; ++t) {
            float* ht = &h[(size_t)t * H];
            rms_norm(ht, L.input_ln, c, xn.data(), H);
            L.q->gemv(xn.data(), q.data());
            L.k->gemv(xn.data(), k.data());
            L.v->gemv(xn.data(), v.data());
            if (!L.q_norm.empty()) for (int hh = 0; hh < nh; ++hh) rms_norm_head(&q[(size_t)hh * hd], L.q_norm, c, hd);
            if (!L.k_norm.empty()) for (int hh = 0; hh < nkv; ++hh) rms_norm_head(&k[(size_t)hh * hd], L.k_norm, c, hd);
            const double th = L.rope_theta > 0 ? L.rope_theta : c.rope_theta, rpos = (past + t) * L.rope_pos_scale;
            rope(q.data(), nh, hd, rpos, th);
            rope(k.data(), nkv, hd, rpos, th);
            ck.insert(ck.end(), k.begin(), k.end());
            cv.insert(cv.end(), v.begin(), v.end());
            const int T = past + t + 1;  // causal: keys 0..past+t
            const int s0 = (L.sliding && c.sliding_window > 0) ? std::max(0, T - c.sliding_window) : 0;  // HF: key s visible iff pos - s < window
            std::vector<float> sc(T);
            for (int hh = 0; hh < nh; ++hh) {
                const int g = hh / rep;
                const float* qh = &q[(size_t)hh * hd];
                float mx = -INFINITY;
                for (int s = s0; s < T; ++s) {
                    const float* kk = &ck[(size_t)s * kd + (size_t)g * hd];
                    float d = 0; for (int i = 0; i < hd; ++i) d += qh[i] * kk[i];
                    d *= scale;
                    if (c.attn_softcap > 0) d = (float)(std::tanh(d / c.attn_softcap) * c.attn_softcap);
                    sc[s] = d; if (sc[s] > mx) mx = sc[s];
                }
                float sum = 0; for (int s = s0; s < T; ++s) { sc[s] = std::exp(sc[s] - mx); sum += sc[s]; }
                float* out = &ao[(size_t)hh * hd];
                for (int i = 0; i < hd; ++i) out[i] = 0;
                for (int s = s0; s < T; ++s) {
                    const float* vv = &cv[(size_t)s * kd + (size_t)g * hd];
                    float w = sc[s] / sum;
                    for (int i = 0; i < hd; ++i) out[i] += w * vv[i];
                }
            }
            L.o->gemv(ao.data(), o.data());
            if (four) { rms_norm(o.data(), L.post_attn_ln, c, tmp.data(), H); o = tmp; }
            for (int i = 0; i < H; ++i) ht[i] = res[(size_t)t * H + i] + o[i];
        }
        if (dump) dump("layer" + std::to_string(l) + ".attn", h, n, H);

        const int I = L.gate->out();
        std::vector<float> g(I), u(I), mo(H);
        res = h;
        for (int t = 0; t < n; ++t) {
            float* ht = &h[(size_t)t * H];
            rms_norm(ht, four ? L.pre_ff_ln : L.post_attn_ln, c, xn.data(), H);
            L.gate->gemv(xn.data(), g.data());
            L.up->gemv(xn.data(), u.data());
            for (int i = 0; i < I; ++i) g[i] = act(g[i], c.gelu) * u[i];
            L.down->gemv(g.data(), mo.data());
            if (four) { rms_norm(mo.data(), L.post_ff_ln, c, tmp.data(), H); mo = tmp; }
            for (int i = 0; i < H; ++i) ht[i] = res[(size_t)t * H + i] + mo[i];
        }
        if (dump) dump("layer" + std::to_string(l) + ".out", h, n, H);
    }
    cache.len = past + n;

    Matrix fn((size_t)n * H);
    for (int t = 0; t < n; ++t) rms_norm(&h[(size_t)t * H], m.final_norm, c, &fn[(size_t)t * H], H);
    if (dump) dump("final_norm", fn, n, H);

    Matrix logits((size_t)n * c.vocab);
    for (int t = 0; t < n; ++t) {
        if (m.lm_head) m.lm_head->gemv(&fn[(size_t)t * H], &logits[(size_t)t * c.vocab]);
        else for (int vv = 0; vv < c.vocab; ++vv) {
            const float* x = &fn[(size_t)t * H];
            float s = 0;
            if (!m.embed.empty()) {
                const float* row = &m.embed[(size_t)vv * H];
                for (int i = 0; i < H; ++i) s += row[i] * x[i];
            } else {
                for (int i = 0; i < H; ++i) s += m.embed_at(vv, i) * x[i];
            }
            logits[(size_t)t * c.vocab + vv] = s;
        }
    }
    if (c.final_softcap > 0) for (auto& x : logits) x = (float)(std::tanh(x / c.final_softcap) * c.final_softcap);
    if (dump) dump("logits", logits, n, c.vocab);
    return logits;
}

}  // namespace weft_lf
