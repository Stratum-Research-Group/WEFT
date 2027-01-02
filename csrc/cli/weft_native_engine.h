// O11 option B, step 3: native generation inside weft-server (WEFT_NATIVE=1).
// Greedy decode with the verified C++ layer loop and the C++ .weft reader. One model, one request at a time
// (a mutex serialises forward passes; the KV cache is per request). Token ids in, token ids out.
// Text in/out needs a TextCodec (step 4); without one, text requests get a clear 501 instead of a fake answer.
#pragma once
#include <chrono>
#include <functional>
#include <random>
#include <cmath>
#include <cstring>
#include <condition_variable>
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
    // Concurrency: forward() only reads the model; the KV cache is per request. A counting limit (WEFT_MAX_CONCURRENT,
    // default 4, 1 = the old serialised behaviour) bounds simultaneous generations.
    std::mutex mu; std::condition_variable cv; int active = 0; int max_active = 4;
    struct Slot {
        Engine& e;
        explicit Slot(Engine& en) : e(en) { std::unique_lock<std::mutex> l(e.mu); e.cv.wait(l, [&] { return e.active < e.max_active; }); ++e.active; }
        ~Slot() { { std::lock_guard<std::mutex> l(e.mu); --e.active; } e.cv.notify_one(); }
    };

    void set_codec(std::unique_ptr<TextCodec> c) {  // tokenizer eos ids also stop generation
        codec = std::move(c);
        for (int id : codec->stop_ids()) if (std::find(eos.begin(), eos.end(), id) == eos.end()) eos.push_back(id);
    }
    void load(const std::string& path) {
        model_path = path;
        if (const char* mc = std::getenv("WEFT_MAX_CONCURRENT")) { int v = std::atoi(mc); if (v < 1 || v > 256) throw std::runtime_error("WEFT_MAX_CONCURRENT must be 1..256"); max_active = v; }
        lm = weft_lf::load_weft_model(path);
        if (const weft_lf::Json* e = lm.container->meta.get("eos_token_id")) {
            if (e->t == weft_lf::Json::Num) eos.push_back((int)e->n);
            else if (e->t == weft_lf::Json::Arr) for (auto& x : e->a) eos.push_back((int)x.n);
        }
    }

    // Generation. temperature <= 0 is greedy (the default, identical to step 3). Otherwise softmax(logits/T), optional top_p
    // nucleus cut, sampled with std::mt19937_64(seed). on_token(id) is called for each emitted token (not for the stop token).
    // Returns generated ids; finish = "stop" or "length".
    std::vector<int> generate(const std::vector<int>& prompt, int max_new, bool use_eos, std::string& finish, double* prefill_s, double* decode_s,
                              double temperature = 0.0, double top_p = 1.0, unsigned long long seed = 0,
                              const std::function<void(int)>& on_token = nullptr) {
        Slot slot(*this);
        const weft_lf::Model& m = lm.model;
        if (prompt.empty()) throw std::runtime_error("empty prompt");
        weft_lf::KVCache cache; std::vector<int> out; finish = "length";
        auto t0 = std::chrono::steady_clock::now();
        weft_lf::Matrix lg = weft_lf::forward(m, prompt, cache);
        auto t1 = std::chrono::steady_clock::now();
        const int V = m.cfg.vocab;
        std::mt19937_64 rng(seed);
        auto pick = [&](const float* r) -> int {
            if (temperature <= 0.0) { int b = 0; for (int v = 1; v < V; ++v) if (r[v] > r[b]) b = v; return b; }
            std::vector<int> idx(V); for (int v = 0; v < V; ++v) idx[v] = v;
            std::sort(idx.begin(), idx.end(), [&](int a, int b) { return r[a] > r[b] || (r[a] == r[b] && a < b); });
            std::vector<double> pr(V); double mx = r[idx[0]], sum = 0;
            for (int k = 0; k < V; ++k) { pr[k] = std::exp((r[idx[k]] - mx) / temperature); sum += pr[k]; }
            int keep = V;
            if (top_p < 1.0) { double c = 0; for (int k = 0; k < V; ++k) { c += pr[k] / sum; if (c >= top_p) { keep = k + 1; break; } } }
            double tot = 0; for (int k = 0; k < keep; ++k) tot += pr[k];
            double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * tot, c = 0;
            for (int k = 0; k < keep; ++k) { c += pr[k]; if (u <= c) return idx[k]; }
            return idx[keep - 1];
        };
        int tok = pick(&lg[(size_t)(prompt.size() - 1) * V]);
        for (int i = 0; i < max_new; ++i) {
            if (use_eos && std::find(eos.begin(), eos.end(), tok) != eos.end()) { finish = "stop"; break; }
            out.push_back(tok);
            if (on_token) on_token(tok);
            if (i + 1 == max_new) break;
            weft_lf::Matrix r = weft_lf::forward(m, {tok}, cache);
            tok = pick(r.data());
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

inline bool send_all(int sock, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(sock, data + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

inline void reply(int sock, int code, const char* status, const std::string& body) {
    std::string resp = std::string("HTTP/1.1 ") + std::to_string(code) + " " + status + "\r\nContent-Type: application/json\r\nContent-Length: " +
        std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n" + body;
    send_all(sock, resp.c_str(), resp.size());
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
        double temp = weft_lf::jnum(j, "temperature", 0.0), top_p = weft_lf::jnum(j, "top_p", 1.0);
        if (temp < 0 || temp > 10) { reply(sock, 400, "Bad Request", "{\"error\":\"temperature must be in [0,10]\"}\n"); return; }
        if (!(top_p > 0 && top_p <= 1.0)) { reply(sock, 400, "Bad Request", "{\"error\":\"top_p must be in (0,1]\"}\n"); return; }
        unsigned long long seed = (unsigned long long)weft_lf::jnum(j, "seed", 0);
        const bool is_chat0 = request.compare(0, 24, "POST /v1/chat/completion") == 0;
        bool stream = false; if (const weft_lf::Json* sb = j.get("stream")) stream = sb->b;
        if (stream) {
            if (!eng.codec) { reply(sock, 400, "Bad Request", "{\"error\":\"stream needs a tokenizer (WEFT_TOKENIZER)\"}\n"); return; }
            std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
            send_all(sock, hdr.c_str(), hdr.size());
            const char* obj = is_chat0 ? "chat.completion.chunk" : "text_completion";
            auto chunk = [&](const std::string& text, const char* fin) {
                std::string d = std::string("data: {\"object\":\"") + obj + "\",\"choices\":[{\"index\":0,";
                if (is_chat0) d += "\"delta\":{\"content\":\"" + json_escape(text) + "\"},"; else d += "\"text\":\"" + json_escape(text) + "\",";
                d += std::string("\"finish_reason\":") + (fin ? std::string("\"") + fin + "\"" : "null") + "}]}\n\n";
                send_all(sock, d.c_str(), d.size());
            };
            std::vector<int> ids; size_t emitted = 0;
            auto flush = [&](bool final_) {
                std::string full = eng.codec->decode(ids);
                size_t upto = full.size();
                if (!final_) {  // hold back an incomplete UTF-8 tail or a replacement char that more bytes may complete
                    size_t k = upto; int back = 0;
                    while (k > emitted && back < 4 && ((unsigned char)full[k - 1] & 0xC0) == 0x80) { --k; ++back; }
                    if (k > emitted && (unsigned char)full[k - 1] >= 0xC0) { int need = ((unsigned char)full[k - 1] >= 0xF0) ? 4 : ((unsigned char)full[k - 1] >= 0xE0) ? 3 : 2; if (upto - (k - 1) < (size_t)need) upto = k - 1; }
                    else if (back > 0 && k == emitted) upto = emitted;
                    if (upto >= 3 && full.compare(upto - 3, 3, "\xEF\xBF\xBD") == 0) upto -= 3;
                }
                if (upto > emitted) { chunk(full.substr(emitted, upto - emitted), nullptr); emitted = upto; }
            };
            std::vector<int> out = eng.generate(prompt, max_new, !ign, finish, &pf, &dc, temp, top_p, seed, [&](int t) { ids.push_back(t); flush(false); });
            flush(true);
            chunk("", finish.c_str());
            const char* done = "data: [DONE]\n\n"; send_all(sock, done, strlen(done));
            return;
        }
        std::vector<int> out = eng.generate(prompt, max_new, !ign, finish, &pf, &dc, temp, top_p, seed);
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
