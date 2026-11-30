// O11 option B, step 3: native generation inside weft-server (WEFT_NATIVE=1).
// Greedy decode with the verified C++ layer loop and the C++ .weft reader. One model, one request at a time
// (a mutex serialises forward passes; the KV cache is per request). Token ids in, token ids out.
// Text in/out needs a TextCodec (step 4); without one, text requests get a clear 501 instead of a fake answer.
#pragma once
#include <chrono>
#include <mutex>
#include <sstream>
#include <sys/socket.h>
#include "weft_model_loader.h"

namespace weft_native {

struct TextCodec {  // implemented by the tokenizer in step 4
    virtual ~TextCodec() = default;
    virtual std::vector<int> encode(const std::string& text, bool add_special) const = 0;
    virtual std::string decode(const std::vector<int>& ids) const = 0;
    virtual std::string render_chat(const weft_lf::Json& messages) const = 0;  // chat template -> prompt text (bos included)
    virtual std::vector<int> stop_ids() const = 0;                              // tokenizer eos id(s)
};

struct Engine {
    weft_lf::LoadedModel lm;
    std::vector<int> eos;
    std::string model_path;
    std::unique_ptr<TextCodec> codec;  // null until step 4
    std::mutex mu;

    void set_codec(std::unique_ptr<TextCodec> c) {  // tokenizer eos ids also stop generation
        codec = std::move(c);
        for (int id : codec->stop_ids()) if (std::find(eos.begin(), eos.end(), id) == eos.end()) eos.push_back(id);
    }
    void load(const std::string& path) {
        model_path = path;
        lm = weft_lf::load_weft_model(path);
        if (const weft_lf::Json* e = lm.container->meta.get("eos_token_id")) {
            if (e->t == weft_lf::Json::Num) eos.push_back((int)e->n);
            else if (e->t == weft_lf::Json::Arr) for (auto& x : e->a) eos.push_back((int)x.n);
        }
    }

    // Greedy generation. Returns generated ids; finish = "stop" or "length".
    std::vector<int> generate(const std::vector<int>& prompt, int max_new, bool use_eos, std::string& finish, double* prefill_s, double* decode_s) {
        std::lock_guard<std::mutex> g(mu);
        const weft_lf::Model& m = lm.model;
        if (prompt.empty()) throw std::runtime_error("empty prompt");
        weft_lf::KVCache cache; std::vector<int> out; finish = "length";
        auto t0 = std::chrono::steady_clock::now();
        weft_lf::Matrix lg = weft_lf::forward(m, prompt, cache);
        auto t1 = std::chrono::steady_clock::now();
        const int V = m.cfg.vocab;
        auto argmax = [&](const float* r) { int b = 0; for (int v = 1; v < V; ++v) if (r[v] > r[b]) b = v; return b; };
        int tok = argmax(&lg[(size_t)(prompt.size() - 1) * V]);
        for (int i = 0; i < max_new; ++i) {
            if (use_eos && std::find(eos.begin(), eos.end(), tok) != eos.end()) { finish = "stop"; break; }
            out.push_back(tok);
            if (i + 1 == max_new) break;
            weft_lf::Matrix r = weft_lf::forward(m, {tok}, cache);
            tok = argmax(r.data());
        }
        auto t2 = std::chrono::steady_clock::now();
        if (prefill_s) *prefill_s = std::chrono::duration<double>(t1 - t0).count();
        if (decode_s) *decode_s = std::chrono::duration<double>(t2 - t1).count();
        return out;
    }
};

// Invalid UTF-8 (partial byte tokens from a sampled model) becomes U+FFFD, one per maximal invalid subpart,
// matching Python errors="replace" / Rust from_utf8_lossy, so responses are always valid JSON text.
inline std::string utf8_sanitize(const std::string& s) {
    std::string r; size_t i = 0, n = s.size();
    while (i < n) {
        unsigned char c = s[i];
        if (c < 0x80) { r += (char)c; ++i; continue; }
        int len = 0; unsigned char lo = 0x80, hi = 0xBF;
        if (c >= 0xC2 && c <= 0xDF) len = 2;
        else if (c >= 0xE0 && c <= 0xEF) { len = 3; if (c == 0xE0) lo = 0xA0; if (c == 0xED) hi = 0x9F; }
        else if (c >= 0xF0 && c <= 0xF4) { len = 4; if (c == 0xF0) lo = 0x90; if (c == 0xF4) hi = 0x8F; }
        if (!len) { r += "\xEF\xBF\xBD"; ++i; continue; }
        size_t j = i + 1; int k = 1; bool ok = true;
        for (; k < len; ++k, ++j) {
            if (j >= n) { ok = false; break; }
            unsigned char d = s[j]; unsigned char l2 = (k == 1) ? lo : 0x80, h2 = (k == 1) ? hi : 0xBF;
            if (d < l2 || d > h2) { ok = false; break; }
        }
        if (ok) { r.append(s, i, len); i += len; } else { r += "\xEF\xBF\xBD"; i = j; }
    }
    return r;
}

inline std::string json_escape(const std::string& raw) {
    const std::string s = utf8_sanitize(raw);
    std::string r; for (unsigned char c : s) { if (c == '"' || c == '\\') { r += '\\'; r += c; } else if (c == '\n') r += "\\n"; else if (c < 0x20) { char b[8]; snprintf(b, 8, "\\u%04x", c); r += b; } else r += c; } return r; }

inline void reply(int sock, int code, const char* status, const std::string& body) {
    std::string resp = std::string("HTTP/1.1 ") + std::to_string(code) + " " + status + "\r\nContent-Type: application/json\r\nContent-Length: " +
        std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n" + body;
    send(sock, resp.c_str(), resp.size(), 0);
}

// Handles POST /v1/completions and /v1/chat/completions. Takes ownership of replying; caller closes the socket.
inline void handle(Engine& eng, int sock, const std::string& request) {
    try {
        size_t he = request.find("\r\n\r\n");
        if (he == std::string::npos) { reply(sock, 400, "Bad Request", "{\"error\":\"no body\"}\n"); return; }
        std::string body = request.substr(he + 4);
        weft_lf::Json j = weft_lf::JsonParser(body.data(), body.size()).parse();
        if (j.t != weft_lf::Json::Obj) { reply(sock, 400, "Bad Request", "{\"error\":\"body must be a JSON object\"}\n"); return; }
        std::vector<int> prompt;
        if (const weft_lf::Json* p = j.get("prompt_ids")) {
            for (auto& x : p->a) prompt.push_back((int)x.n);
        } else if (eng.codec) {
            if (const weft_lf::Json* msgs = j.get("messages")) prompt = eng.codec->encode(eng.codec->render_chat(*msgs), false);
            else if (const weft_lf::Json* t = j.get("prompt")) prompt = eng.codec->encode(t->s, true);
        } else {
            reply(sock, 501, "Not Implemented", "{\"error\":\"no tokenizer loaded: set WEFT_TOKENIZER=<dir with tokenizer.json> or send prompt_ids (array of token ids)\"}\n");
            return;
        }
        if (prompt.empty()) { reply(sock, 400, "Bad Request", "{\"error\":\"empty prompt\"}\n"); return; }
        for (int id : prompt) if (id < 0 || id >= eng.lm.model.cfg.vocab) { reply(sock, 400, "Bad Request", "{\"error\":\"token id out of range\"}\n"); return; }
        int max_new = (int)weft_lf::jnum(j, "max_tokens", 16); if (max_new < 1) max_new = 1; if (max_new > 4096) max_new = 4096;
        bool ign = false; if (const weft_lf::Json* b = j.get("ignore_eos")) ign = b->b;
        std::string finish; double pf = 0, dc = 0;
        std::vector<int> out = eng.generate(prompt, max_new, !ign, finish, &pf, &dc);
        std::ostringstream o;
        const bool is_chat = request.compare(0, 24, "POST /v1/chat/completion") == 0;
        o << "{\"object\":\"" << (is_chat ? "chat.completion" : "text_completion") << "\",\"model\":\"" << json_escape(eng.model_path) << "\",\"choices\":[{\"index\":0,\"token_ids\":[";
        for (size_t i = 0; i < out.size(); ++i) o << (i ? "," : "") << out[i];
        o << "],";
        if (is_chat && eng.codec) o << "\"message\":{\"role\":\"assistant\",\"content\":\"" << json_escape(eng.codec->decode(out)) << "\"},";
        o << "\"text\":";
        if (eng.codec) o << "\"" << json_escape(eng.codec->decode(out)) << "\""; else o << "null";
        o << ",\"finish_reason\":\"" << finish << "\"}],\"usage\":{\"prompt_tokens\":" << prompt.size() << ",\"completion_tokens\":" << out.size()
          << "},\"timing\":{\"prefill_s\":" << pf << ",\"decode_s\":" << dc << ",\"decode_tok_per_s\":" << (dc > 0 ? out.size() / dc : 0.0) << "}}\n";
        reply(sock, 200, "OK", o.str());
    } catch (const std::exception& e) {
        reply(sock, 500, "Internal Server Error", std::string("{\"error\":\"") + json_escape(e.what()) + "\"}\n");
    }
}

}  // namespace weft_native
