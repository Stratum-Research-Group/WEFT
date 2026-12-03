// Builds a weft_lf::Model straight from a .weft container, mirroring UniversalSubBitModel in weft/serve_any.py
// (architecture from the HF config stored in the metadata, tied tensors, dense embeddings/norms, factored linears).
#pragma once
#include <cstdlib>
#include <iostream>
#include <algorithm>
#include <cctype>
#include <regex>
#include "weft_container.h"

namespace weft_lf {

struct LoadedModel {
    std::unique_ptr<Container> container;
    Model model;
    int detected_layers = 0;
};

inline double jnum(const Json& j, const char* k, double dflt) {
    auto p = j.get(k); return (p && p->t == Json::Num) ? p->n : dflt; }

inline LoadedModel load_weft_model(const std::string& path, int max_layers = 0, bool check_crc = true) {
    LoadedModel lm; lm.container.reset(new Container());
    Container& c = *lm.container; c.load(path, check_crc);
    Json cfg = c.meta;
    if (const Json* tc = cfg.get("text_config")) if (tc->t == Json::Obj)
        for (auto& kv : tc->o) { bool found = false; for (auto& x : cfg.o) if (x.first == kv.first) { x.second = kv.second; found = true; } if (!found) cfg.o.push_back(kv); }
    std::string name;
    for (const char* k : {"model_type", "architecture", "arch"}) if (auto p = cfg.get(k)) if (p->t == Json::Str) name += " " + p->s;
    if (auto p = cfg.get("architectures")) if (p->t == Json::Arr) for (auto& x : p->a) name += " " + x.s;
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char ch) { return std::tolower(ch); });
    const bool gemma = name.find("gemma") != std::string::npos;

    auto find_sub = [&](const std::string& n) -> std::shared_ptr<SubbitEntry> {
        auto it = c.subbit.find(n); if (it != c.subbit.end()) return it->second;
        std::string alt = (n.size() > 7 && n.compare(n.size() - 7, 7, ".weight") == 0) ? n.substr(0, n.size() - 7) : n + ".weight";
        it = c.subbit.find(alt); return it == c.subbit.end() ? nullptr : it->second; };
    auto find_e8 = [&](const std::string& n) -> std::shared_ptr<E8Entry> {
        auto it = c.e8.find(n); if (it != c.e8.end()) return it->second;
        std::string alt = (n.size() > 7 && n.compare(n.size() - 7, 7, ".weight") == 0) ? n.substr(0, n.size() - 7) : n + ".weight";
        it = c.e8.find(alt); return it == c.e8.end() ? nullptr : it->second; };
    auto tied = [&](const std::string& n) -> std::string {
        if (const Json* t = cfg.get("tied_tensors")) if (const Json* s = t->get(n)) return s->s; return ""; };

    int maxl = -1; std::regex re("model\\.layers\\.(\\d+)\\.");
    for (auto& kv : c.subbit) { std::smatch m; if (std::regex_search(kv.first, m, re)) maxl = std::max(maxl, std::stoi(m[1])); }
    for (auto& kv : c.e8) { std::smatch m; if (std::regex_search(kv.first, m, re)) maxl = std::max(maxl, std::stoi(m[1])); }
    lm.detected_layers = maxl >= 0 ? maxl + 1 : 1;
    int L = lm.detected_layers; if (max_layers > 0) L = std::min(L, max_layers);

    Config& k = lm.model.cfg;
    k.layers = L;
    if (!c.dense.count("model.embed_tokens.weight")) throw std::runtime_error("model.embed_tokens.weight is not stored dense; reconvert with the dense-embedding converter");
    const auto es = c.dense_shape("model.embed_tokens.weight");
    k.vocab = (int)es[0]; k.hidden = (int)jnum(cfg, "hidden_size", (double)es[1]);
    if (c.dense.count("model.embed_tokens.weight.__i4scale__")) {
        const auto& ed = c.dense.at("model.embed_tokens.weight");
        lm.model.embed_i4.assign(ed.ptr, ed.ptr + ed.len);
        lm.model.embed_scales = c.dense_f32("model.embed_tokens.weight.__i4scale__");
    } else if (c.dense.count("model.embed_tokens.weight.__i8scale__")) {
        const auto& ed = c.dense.at("model.embed_tokens.weight");
        lm.model.embed_i8.resize(ed.len);
        memcpy(lm.model.embed_i8.data(), ed.ptr, ed.len);
        lm.model.embed_scales = c.dense_f32("model.embed_tokens.weight.__i8scale__");
    } else {
        lm.model.embed = c.dense_f32("model.embed_tokens.weight");
    }
    double heads = jnum(cfg, "num_attention_heads", 0), kvh = jnum(cfg, "num_key_value_heads", heads);
    double hd = jnum(cfg, "head_dim", heads ? (double)k.hidden / heads : 0);
    auto q0_sub = find_sub("model.layers.0.self_attn.q_proj.weight"), k0_sub = find_sub("model.layers.0.self_attn.k_proj.weight");
    auto q0_e8 = find_e8("model.layers.0.self_attn.q_proj.weight"), k0_e8 = find_e8("model.layers.0.self_attn.k_proj.weight");
    int q0_out = q0_sub ? q0_sub->out : (q0_e8 ? q0_e8->out : 0);
    int k0_out = k0_sub ? k0_sub->out : (k0_e8 ? k0_e8->out : 0);
    if (!q0_out || !k0_out) throw std::runtime_error("layer 0 q/k projections missing");
    if (!(hd && heads && kvh && heads * hd == q0_out && kvh * hd == k0_out)) {  // same fallback as serve_any._heads
        bool ok = false;
        for (int h : {256, 128, 96, 64, 32}) if (q0_out % h == 0 && k0_out % h == 0 && (q0_out / h) % (k0_out / h) == 0) {
            heads = q0_out / h; kvh = k0_out / h; hd = h; ok = true; break; }
        if (!ok) throw std::runtime_error("cannot infer head layout");
    }
    k.heads = (int)heads; k.kv_heads = (int)kvh; k.head_dim = (int)hd;
    k.rope_theta = jnum(cfg, "rope_theta", 10000.0); if (k.rope_theta == 0) k.rope_theta = 10000.0;
    k.eps = jnum(cfg, "rms_norm_eps", 1e-6); if (k.eps == 0) k.eps = 1e-6;
    k.norm_offset = gemma ? 1.0 : 0.0; k.embed_scale = gemma ? std::sqrt((double)k.hidden) : 1.0;
    std::string act = gemma ? "gelu_pytorch_tanh" : "silu";
    for (const char* key : {"hidden_act", "hidden_activation"}) if (auto p = cfg.get(key)) if (p->t == Json::Str && !p->s.empty()) act = p->s;
    std::transform(act.begin(), act.end(), act.begin(), [](unsigned char ch) { return std::tolower(ch); });
    k.gelu = act.find("gelu") != std::string::npos;
    double qpas = jnum(cfg, "query_pre_attn_scalar", 0); k.attn_scale = qpas ? std::pow(qpas, -0.5) : 0.0;

    const bool gemma2 = name.find("gemma2") != std::string::npos;
    const bool gemma_newer = name.find("gemma3") != std::string::npos || name.find("gemma4") != std::string::npos || name.find("gemma-3") != std::string::npos || name.find("gemma-4") != std::string::npos;
    std::vector<bool> sliding_layers(L, false);
    bool g3 = false; double g3_local_theta = 0, g3_global_theta = 0, g3_global_scale = 1.0;
    k.attn_softcap = jnum(cfg, "attn_logit_softcapping", 0.0); k.final_softcap = jnum(cfg, "final_logit_softcapping", 0.0);
    if (gemma2 || cfg.get("layer_types")) {
        k.sliding_window = (int)jnum(cfg, "sliding_window", 0.0);
        if (const Json* lt = cfg.get("layer_types"); lt && lt->t == Json::Arr) {
            for (int l = 0; l < L && l < (int)lt->a.size(); ++l) sliding_layers[l] = lt->a[l].s.find("sliding") != std::string::npos;
        } else if (gemma2) for (int l = 0; l < L; ++l) sliding_layers[l] = (l % 2 == 0);  // HF Gemma2: even layers are sliding
    }
    const bool mistral = name.find("mistral") != std::string::npos && name.find("mixtral") == std::string::npos;
    if (mistral && jnum(cfg, "sliding_window", 0.0) > 0) {  // HF MistralModel: every layer uses the window
        k.sliding_window = (int)jnum(cfg, "sliding_window", 0.0);
        for (int l = 0; l < L; ++l) sliding_layers[l] = true;
    }
    if (name.find("qwen2") != std::string::npos || name.find("qwen3") != std::string::npos) if (const Json* u = cfg.get("use_sliding_window")) if (u->t == Json::Bool && u->b)
        throw std::runtime_error("qwen2/qwen3 with use_sliding_window=true is not implemented in the C++ path (per-layer max_window_layers rule): refusing to load");
    for (const char* moe : {"num_local_experts", "num_experts", "n_routed_experts", "kv_lora_rank"})
        if (const Json* v = cfg.get(moe)) if (v->t == Json::Num && v->n > 0)
            throw std::runtime_error(std::string("MoE/MLA model (config key ") + moe + ") is not supported by the C++ path: refusing to load");
    // Gemma3 text-only checkpoints (Gemma3ForCausalLM / gemma3_text, e.g. gemma-3-1b-it). The multimodal wrapper, Gemma3n and Gemma4 stay refused.
    const bool gemma3_text = (name.find("gemma3_text") != std::string::npos || name.find("gemma3forcausallm") != std::string::npos)
        && name.find("conditionalgeneration") == std::string::npos && name.find("gemma3n") == std::string::npos;
    if (gemma3_text) {
        auto rp = [&](const char* kind, const char* key) -> const Json* { const Json* r = cfg.get("rope_parameters"); if (r && r->t == Json::Obj) if (const Json* kk = r->get(kind)) if (kk->t == Json::Obj) return kk->get(key); return nullptr; };
        double gtheta = 1000000.0, ltheta = 10000.0, gscale = 1.0;
        if (const Json* v = rp("full_attention", "rope_theta"); v && v->t == Json::Num) gtheta = v->n; else gtheta = jnum(cfg, "rope_theta", gtheta);
        if (const Json* v = rp("sliding_attention", "rope_theta"); v && v->t == Json::Num) ltheta = v->n; else ltheta = jnum(cfg, "rope_local_base_freq", ltheta);
        std::string gtype = "default"; double gfactor = 1.0;
        if (const Json* t = rp("full_attention", "rope_type"); t && t->t == Json::Str) { gtype = t->s; if (const Json* f = rp("full_attention", "factor"); f && f->t == Json::Num) gfactor = f->n; }
        else if (const Json* rs = cfg.get("rope_scaling"); rs && rs->t == Json::Obj) {
            if (const Json* t2 = rs->get("rope_type")) gtype = t2->s; else if (const Json* t3 = rs->get("type")) gtype = t3->s;
            if (const Json* f = rs->get("factor"); f && f->t == Json::Num) gfactor = f->n; }
        if (gtype == "linear") gscale = 1.0 / gfactor;
        else if (gtype != "default") throw std::runtime_error("gemma3 rope scaling type '" + gtype + "' is not implemented in the C++ path: refusing to load");
        k.sliding_window = (int)jnum(cfg, "sliding_window", 0.0);
        if (k.sliding_window <= 0) throw std::runtime_error("gemma3: sliding_window missing in config: refusing to load");
        if (const Json* lt = cfg.get("layer_types"); lt && lt->t == Json::Arr) {
            for (int l = 0; l < L && l < (int)lt->a.size(); ++l) sliding_layers[l] = lt->a[l].s.find("sliding") != std::string::npos;
        } else { int pat = (int)jnum(cfg, "sliding_window_pattern", jnum(cfg, "_sliding_window_pattern", 6.0)); if (pat < 1) pat = 6;
            for (int l = 0; l < L; ++l) sliding_layers[l] = ((l + 1) % pat) != 0; }
        g3_local_theta = ltheta; g3_global_theta = gtheta; g3_global_scale = gscale; g3 = true;
    } else if (gemma_newer) {
        const char* allow = std::getenv("WEFT_ALLOW_UNSUPPORTED");
        const std::string msg = name + ": this Gemma3/Gemma3n/Gemma4 variant needs features the C++ path does not implement (multimodal wrapper tensor names, per-layer inputs, ...), so its output would be wrong. "
                                       "Refusing to load. Set WEFT_ALLOW_UNSUPPORTED=1 to load anyway for debugging (output is NOT valid).";
        if (!(allow && allow[0] == '1')) throw std::runtime_error(msg);
        std::cerr << "[WARN] " << msg << "\n";
    }
    auto lin = [&](const std::string& n) -> std::unique_ptr<Linear> {
        if (auto e = find_e8(n)) return std::make_unique<E8Linear>(e);
        auto s = find_sub(n); if (!s) throw std::runtime_error("missing factorized tensor " + n);
        return std::make_unique<SubbitLinear>(s); };
    auto opt = [&](const std::string& n) { return c.dense.count(n) ? c.dense_f32(n) : std::vector<float>(); };
    lm.model.layers.resize(L);
    for (int l = 0; l < L; ++l) {
        std::string p = "model.layers." + std::to_string(l) + "."; auto& Ly = lm.model.layers[l];
        Ly.sliding = sliding_layers[l];
        if (g3) { Ly.rope_theta = sliding_layers[l] ? g3_local_theta : g3_global_theta; Ly.rope_pos_scale = sliding_layers[l] ? 1.0 : g3_global_scale; }
        Ly.q = lin(p + "self_attn.q_proj.weight"); Ly.k = lin(p + "self_attn.k_proj.weight"); Ly.v = lin(p + "self_attn.v_proj.weight");
        Ly.o = lin(p + "self_attn.o_proj.weight"); Ly.gate = lin(p + "mlp.gate_proj.weight"); Ly.up = lin(p + "mlp.up_proj.weight");
        Ly.down = lin(p + "mlp.down_proj.weight");
        Ly.input_ln = opt(p + "input_layernorm.weight"); Ly.post_attn_ln = opt(p + "post_attention_layernorm.weight");
        Ly.pre_ff_ln = opt(p + "pre_feedforward_layernorm.weight"); Ly.post_ff_ln = opt(p + "post_feedforward_layernorm.weight");
        Ly.q_norm = opt(p + "self_attn.q_norm.weight"); Ly.k_norm = opt(p + "self_attn.k_norm.weight");
    }
    lm.model.final_norm = opt("model.norm.weight");
    if (c.dense.count("lm_head.weight")) {
        const auto hs = c.dense_shape("lm_head.weight");
        lm.model.lm_head = std::make_unique<DenseLinear>((int)hs[0], (int)hs[1], c.dense_f32("lm_head.weight"));
    } else if (auto s = find_sub("lm_head.weight")) lm.model.lm_head = std::make_unique<SubbitLinear>(s);
    else if (!tied("lm_head.weight").empty() && tied("lm_head.weight") != "model.embed_tokens.weight")
        throw std::runtime_error("lm_head tied to unsupported source " + tied("lm_head.weight"));
    return lm;
}

}  // namespace weft_lf
