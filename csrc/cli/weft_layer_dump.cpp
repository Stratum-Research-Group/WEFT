// Layer-by-layer checker: loads a WLB1 bundle (scripts/export_layer_bundle.py), runs the C++ forward
// and compares every stage with the activations serve_any.py produced. Exit 0 = all stages within tol.
// Build: g++ -O3 -march=native -std=c++17 csrc/cli/weft_layer_dump.cpp -o build/weft_layer_dump
// Run:   build/weft_layer_dump model.wlb [--tol 1e-3] [--time N] [--weft MODEL.weft]
// With --weft the weights are read from the .weft container by the C++ sub-bit reader (the bundle then only needs ids + expected stages).
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include "weft_model_loader.h"
using namespace weft_lf;

struct Entry { std::string name; std::vector<int> shape; size_t off; };

int main(int argc, char** argv) {
    if (argc < 2) { std::cerr << "usage: weft_layer_dump bundle.wlb [--tol T] [--time N]\n"; return 2; }
    double tol = 1e-3; int timeN = 0; std::string weftPath;
    for (int i = 2; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--tol")) tol = atof(argv[i + 1]);
        else if (!strcmp(argv[i], "--time")) timeN = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--weft")) weftPath = argv[i + 1];
        else { std::cerr << "FAIL: unknown arg " << argv[i] << "\n"; return 2; }
    }
    try {
        std::ifstream f(argv[1], std::ios::binary);
        if (!f) throw std::runtime_error("cannot open bundle");
        std::string line; std::getline(f, line);
        if (line != "WLB1") throw std::runtime_error("bad magic (not a WLB1 bundle)");
        Model m; Config& c = m.cfg;
        std::vector<int> ids; std::map<std::string, Entry> tens, exp; std::vector<std::string> exp_order;
        while (std::getline(f, line) && line != "END") {
            std::istringstream is(line); std::string kind; is >> kind;
            if (kind == "cfg") {
                std::string k, v; is >> k >> v;
                if (k == "hidden") c.hidden = stoi(v); else if (k == "heads") c.heads = stoi(v);
                else if (k == "kv_heads") c.kv_heads = stoi(v); else if (k == "head_dim") c.head_dim = stoi(v);
                else if (k == "layers") c.layers = stoi(v); else if (k == "vocab") c.vocab = stoi(v);
                else if (k == "rope_theta") c.rope_theta = stod(v); else if (k == "eps") c.eps = stod(v);
                else if (k == "norm_offset") c.norm_offset = stod(v); else if (k == "embed_scale") c.embed_scale = stod(v);
                else if (k == "gelu") c.gelu = stoi(v) != 0; else if (k == "attn_scale") c.attn_scale = stod(v);
                else throw std::runtime_error("unknown cfg key " + k);
            } else if (kind == "ids") { int n; is >> n; ids.resize(n); for (auto& x : ids) is >> x; }
            else if (kind == "tensor" || kind == "expect") {
                Entry e; int nd; is >> e.name >> nd; e.shape.resize(nd); for (auto& d : e.shape) is >> d; is >> e.off;
                if (kind == "tensor") tens[e.name] = e; else { exp[e.name] = e; exp_order.push_back(e.name); }
            } else throw std::runtime_error("bad header line: " + line);
        }
        std::streamoff base = f.tellg();
        auto read = [&](const Entry& e) {
            size_t n = 1; for (int d : e.shape) n *= d;
            std::vector<float> v(n); f.clear(); f.seekg(base + (std::streamoff)(e.off * 4));
            f.read(reinterpret_cast<char*>(v.data()), n * 4);
            if (!f) throw std::runtime_error("bundle truncated reading " + e.name);
            return v;
        };
        auto need = [&](const std::string& n) -> const Entry& {
            auto it = tens.find(n); if (it == tens.end()) throw std::runtime_error("bundle lacks tensor " + n); return it->second; };
        auto lin = [&](const std::string& n) { const Entry& e = need(n);
            auto d = std::make_unique<DenseLinear>(e.shape[0], e.shape[1], read(e));
            auto b = tens.find(n + ".bias"); if (b != tens.end()) { d->bias = read(b->second); if ((int)d->bias.size() != d->n_out) throw std::runtime_error("bias size mismatch for " + n); }
            return d; };
        auto opt = [&](const std::string& n) { auto it = tens.find(n); return it == tens.end() ? std::vector<float>() : read(it->second); };
        LoadedModel lmw;
        if (!weftPath.empty()) {
            lmw = load_weft_model(weftPath, c.layers);
            m = std::move(lmw.model);
            printf("loaded %s with the C++ sub-bit reader: %d layers (of %d), hidden %d, heads %d/%d x %d, vocab %d\n", weftPath.c_str(),
                   m.cfg.layers, lmw.detected_layers, m.cfg.hidden, m.cfg.heads, m.cfg.kv_heads, m.cfg.head_dim, m.cfg.vocab);
        }
        Config& c2 = m.cfg;
        if (weftPath.empty()) {
        if (!c.hidden || !c.heads || !c.kv_heads || !c.head_dim || !c.layers || !c.vocab) throw std::runtime_error("incomplete cfg");
        m.embed = read(need("embed"));
        m.layers.resize(c.layers);
        for (int l = 0; l < c.layers; ++l) {
            std::string p = "layer." + std::to_string(l) + ".";
            auto& L = m.layers[l];
            L.q = lin(p + "self_attn.q_proj"); L.k = lin(p + "self_attn.k_proj"); L.v = lin(p + "self_attn.v_proj");
            L.o = lin(p + "self_attn.o_proj"); L.gate = lin(p + "mlp.gate_proj"); L.up = lin(p + "mlp.up_proj");
            L.down = lin(p + "mlp.down_proj");
            L.input_ln = opt(p + "input_layernorm"); L.post_attn_ln = opt(p + "post_attention_layernorm");
            L.pre_ff_ln = opt(p + "pre_feedforward_layernorm"); L.post_ff_ln = opt(p + "post_feedforward_layernorm");
            L.q_norm = opt(p + "self_attn.q_norm"); L.k_norm = opt(p + "self_attn.k_norm");
        }
        m.final_norm = opt("model.norm");
        if (tens.count("lm_head")) m.lm_head = lin("lm_head");
        }
        const Config& cc = c2; (void)cc;

        int fails = 0; Matrix full_logits;
        printf("%-18s %-12s %-12s %s\n", "stage", "max|diff|", "mean|diff|", "result");
        std::map<std::string, Matrix> got;
        KVCache cache;
        Matrix logits = forward(m, ids, cache, [&](const std::string& n, const Matrix& x, int, int) { got[n] = x; });
        full_logits = logits;
        for (const auto& n : exp_order) {
            std::vector<float> want = read(exp[n]);
            auto it = got.find(n);
            if (it == got.end() || it->second.size() != want.size()) { printf("%-18s MISSING/SHAPE\n", n.c_str()); ++fails; continue; }
            double mx = 0, sum = 0;
            for (size_t i = 0; i < want.size(); ++i) { double d = std::fabs((double)want[i] - it->second[i]); mx = std::max(mx, d); sum += d; }
            bool ok = mx < tol; if (!ok) ++fails;
            printf("%-18s %-12.3e %-12.3e %s\n", n.c_str(), mx, sum / want.size(), ok ? "PASS" : "FAIL");
        }
        // top-token agreement vs Python logits
        { std::vector<float> want = read(exp["logits"]); int agree = 0, n = (int)ids.size();
          for (int t = 0; t < n; ++t) { int a = 0, b = 0;
            for (int v = 1; v < c.vocab; ++v) { if (want[(size_t)t*c.vocab+v] > want[(size_t)t*c.vocab+a]) a = v;
                                               if (full_logits[(size_t)t*c.vocab+v] > full_logits[(size_t)t*c.vocab+b]) b = v; }
            agree += (a == b); }
          printf("top-token agreement: %d/%d %s\n", agree, n, agree == n ? "PASS" : "FAIL"); if (agree != n) ++fails; }
        // KV-cache decode must equal the full pass
        { KVCache c2; int n = (int)ids.size();
          std::vector<int> head(ids.begin(), ids.begin() + n - 2);
          Matrix a = forward(m, head, c2); double mx = 0;
          for (int t = n - 2; t < n; ++t) { Matrix r = forward(m, {ids[t]}, c2);
            for (int v = 0; v < c.vocab; ++v) mx = std::max(mx, (double)std::fabs(r[v] - full_logits[(size_t)t * c.vocab + v])); }
          bool ok = mx < 1e-4; if (!ok) ++fails;
          printf("%-18s %-12.3e %-12s %s\n", "cached-vs-full", mx, "", ok ? "PASS" : "FAIL"); }
        if (timeN > 0) {
            KVCache c3; forward(m, ids, c3); int tok = ids.back();
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < timeN; ++i) { Matrix r = forward(m, {tok}, c3); int b = 0;
                for (int v = 1; v < c.vocab; ++v) { if (r[v] > r[b]) b = v; }
                tok = b; }
            double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("decode: %d tokens in %.3fs = %.1f tok/s (dense fp32 reference loop, informational)\n", timeN, s, timeN / s);
        }
        printf("%s\n", fails ? "RESULT: FAIL" : "RESULT: PASS");
        return fails ? 1 : 0;
    } catch (const std::exception& e) { std::cerr << "FAIL: " << e.what() << "\n"; return 2; }
}
