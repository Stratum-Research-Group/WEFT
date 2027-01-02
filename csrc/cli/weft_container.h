// Reader for the .weft container written by weft/format.py (header 68 bytes, JSON metadata, JSON table, payload),
// plus an exact C++ port of WeftSubBitLinear.forward (dual-path factored binary linear).
// Fails loudly: bad magic, checksum mismatch, zlib-compressed entries, truncated payload all throw.
#pragma once
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include "weft_layer_forward.h"
#include "../avx512/e8_polytope_avx512.h"

namespace weft_lf {

// ---------------- minimal JSON ----------------
struct Json {
    enum T { Null, Bool, Num, Str, Arr, Obj } t = Null;
    bool b = false; double n = 0; std::string s;
    std::vector<Json> a; std::vector<std::pair<std::string, Json>> o;
    const Json* get(const std::string& k) const {
        for (auto& kv : o) if (kv.first == k) return &kv.second; return nullptr; }
    bool has(const std::string& k) const { return get(k) != nullptr; }
    const Json& at(const std::string& k) const { auto p = get(k); if (!p) throw std::runtime_error("json: missing key " + k); return *p; }
};
struct JsonParser {
    const char* p; const char* e;
    JsonParser(const char* b, size_t n) : p(b), e(b + n) {}
    void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r')) ++p; }
    [[noreturn]] void fail(const char* m) { throw std::runtime_error(std::string("json parse error: ") + m); }
    Json parse() { Json j = value(); ws(); return j; }
    Json value() {
        ws(); if (p >= e) fail("eof");
        Json j;
        if (*p == '{') { ++p; j.t = Json::Obj; ws();
            if (*p == '}') { ++p; return j; }
            for (;;) { ws(); std::string k = str(); ws(); if (*p != ':') fail("colon"); ++p;
                j.o.emplace_back(k, value()); ws();
                if (*p == ',') { ++p; continue; } if (*p == '}') { ++p; break; } fail("object"); } }
        else if (*p == '[') { ++p; j.t = Json::Arr; ws();
            if (*p == ']') { ++p; return j; }
            for (;;) { j.a.push_back(value()); ws();
                if (*p == ',') { ++p; continue; } if (*p == ']') { ++p; break; } fail("array"); } }
        else if (*p == '"') { j.t = Json::Str; j.s = str(); }
        else if (!strncmp(p, "true", 4)) { p += 4; j.t = Json::Bool; j.b = true; }
        else if (!strncmp(p, "false", 5)) { p += 5; j.t = Json::Bool; }
        else if (!strncmp(p, "null", 4)) { p += 4; }
        else if (!strncmp(p, "NaN", 3)) { p += 3; j.t = Json::Num; j.n = NAN; }
        else if (!strncmp(p, "Infinity", 8)) { p += 8; j.t = Json::Num; j.n = INFINITY; }
        else if (!strncmp(p, "-Infinity", 9)) { p += 9; j.t = Json::Num; j.n = -INFINITY; }
        else { char* end; j.t = Json::Num; j.n = strtod(p, &end); if (end == p) fail("value"); p = end; }
        return j;
    }
    std::string str() {
        if (*p != '"') fail("string"); ++p; std::string r;
        while (p < e && *p != '"') {
            if (*p == '\\') { ++p; char c = *p++;
                switch (c) { case 'n': r += '\n'; break; case 't': r += '\t'; break; case 'r': r += '\r'; break;
                    case 'b': r += '\b'; break; case 'f': r += '\f'; break;
                    case 'u': { unsigned cp = (unsigned)strtoul(std::string(p, 4).c_str(), nullptr, 16); p += 4;
                        if (cp >= 0xD800 && cp < 0xDC00 && p + 6 <= e && p[0] == '\\' && p[1] == 'u') {  // surrogate pair -> one code point
                            unsigned lo = (unsigned)strtoul(std::string(p + 2, 4).c_str(), nullptr, 16);
                            if (lo >= 0xDC00 && lo < 0xE000) { cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00); p += 6; } }
                        if (cp >= 0x10000) { r += (char)(0xF0 | (cp >> 18)); r += (char)(0x80 | ((cp >> 12) & 63)); r += (char)(0x80 | ((cp >> 6) & 63)); r += (char)(0x80 | (cp & 63)); break; }
                        if (cp < 0x80) r += (char)cp; else if (cp < 0x800) { r += (char)(0xC0 | (cp >> 6)); r += (char)(0x80 | (cp & 63)); }
                        else { r += (char)(0xE0 | (cp >> 12)); r += (char)(0x80 | ((cp >> 6) & 63)); r += (char)(0x80 | (cp & 63)); } break; }
                    default: r += c; }
            } else r += *p++;
        }
        if (p >= e) fail("unterminated string"); ++p; return r;
    }
};

inline float half_to_float(uint16_t h) {
    uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023, f;
    if (e == 0) { if (m == 0) f = s << 31; else { e = 1; while (!(m & 1024)) { m <<= 1; --e; } m &= 1023; f = (s << 31) | ((e + 112) << 23) | (m << 13); } }
    else if (e == 31) f = (s << 31) | 0x7F800000 | (m << 13);
    else f = (s << 31) | ((e + 112) << 23) | (m << 13);
    float r; memcpy(&r, &f, 4); return r;
}

inline uint32_t crc32_buf(const uint8_t* d, size_t n) {
    static uint32_t tab[256]; static bool init = false;
    if (!init) { for (uint32_t i = 0; i < 256; ++i) { uint32_t c = i; for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1; tab[i] = c; } init = true; }
    uint32_t c = 0xFFFFFFFFu; for (size_t i = 0; i < n; ++i) c = tab[(c ^ d[i]) & 255] ^ (c >> 8); return c ^ 0xFFFFFFFFu;
}

inline std::vector<uint8_t> zlib_decompress_buf(const uint8_t* src, size_t src_len, size_t hint_out_len = 0) {
    using uncompress_fn = int (*)(uint8_t*, unsigned long*, const uint8_t*, unsigned long);
    static uncompress_fn fn = nullptr;
    static bool tried = false;
    if (!tried) {
        tried = true;
        if (void* h = dlopen("libz.so.1", RTLD_LAZY)) {
            fn = (uncompress_fn)dlsym(h, "uncompress");
        }
    }
    if (!fn) throw std::runtime_error("libz.so.1 not available for zlib decompression");
    unsigned long cap = hint_out_len > 0 ? (unsigned long)hint_out_len : (unsigned long)(src_len * 4 + 1024);
    for (int attempt = 0; attempt < 6; ++attempt) {
        std::vector<uint8_t> out(cap);
        unsigned long out_len = cap;
        int rc = fn(out.data(), &out_len, src, (unsigned long)src_len);
        if (rc == 0) { out.resize(out_len); return out; }
        if (rc == -5) { cap *= 2; continue; }  // Z_BUF_ERROR
        throw std::runtime_error("zlib uncompress failed");
    }
    throw std::runtime_error("zlib uncompress buffer exhausted");
}

struct DenseEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    const uint8_t* ptr = nullptr;
    size_t len = 0;
    std::shared_ptr<std::vector<uint8_t>> owned;
};
struct PathEntry { std::vector<uint32_t> u, v; std::vector<float> h, l, g; };
struct SubbitEntry { int in = 0, out = 0, rank = 0, words = 0; std::vector<PathEntry> paths; std::vector<float> bias; };
struct E8Shell {
    std::vector<int8_t> q_int8;
    std::vector<float> block_scale, scale_h, super_scale;
    std::vector<uint8_t> bs_u8, root_idx, q_packed4;
    bool u4_scales = false;
    bool is_leech24 = false;
};
struct E8Entry {
    int in = 0, out = 0, num_blocks = 0, block_dim = 0;
    std::vector<E8Shell> shells;
    std::vector<float> scale_g, bias, signs_in, smooth_scales;
    std::vector<int8_t> cb_i8;
};

struct Container {
    static constexpr size_t HEADER = 68;  // struct "<8sHHIIIIIIQQ16s" in weft/format.py
    void* map = nullptr; size_t size = 0;
    Json meta;
    std::map<std::string, DenseEntry> dense;
    std::map<std::string, std::shared_ptr<SubbitEntry>> subbit;
    std::map<std::string, std::shared_ptr<E8Entry>> e8;
    ~Container() { if (map) munmap(map, size); }

    static const uint8_t* need(const uint8_t* base, size_t size, size_t off, size_t len, const char* what) {
        if (off + len > size) throw std::runtime_error(std::string("truncated container reading ") + what); return base + off; }

    void load(const std::string& path, bool check_crc = true) {
        int fd = open(path.c_str(), O_RDONLY); if (fd < 0) throw std::runtime_error("cannot open " + path);
        struct stat sb; fstat(fd, &sb); size = sb.st_size;
        map = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0); close(fd);
        if (map == MAP_FAILED) { map = nullptr; throw std::runtime_error("mmap failed"); }
        const uint8_t* b = (const uint8_t*)map;
        need(b, size, 0, HEADER, "header");
        if (memcmp(b, "WEFTMOD", 7) != 0) throw std::runtime_error("bad magic: not a .weft container");
        uint16_t minor; memcpy(&minor, b + 10, 2);
        uint32_t meta_len; memcpy(&meta_len, b + 16, 4);
        uint64_t checksum; memcpy(&checksum, b + 44, 8);
        size_t off = HEADER;
        const uint8_t* mp = need(b, size, off, meta_len, "metadata"); off += meta_len;
        meta = JsonParser((const char*)mp, meta_len).parse();
        uint32_t table_len; memcpy(&table_len, need(b, size, off, 4, "table length"), 4); off += 4;
        const uint8_t* tp = need(b, size, off, table_len, "table"); off += table_len;
        Json table = JsonParser((const char*)tp, table_len).parse();
        const uint8_t* payload = b + off; size_t plen = size - off;
        if (minor >= 1 && check_crc) {
            uint32_t actual = crc32_buf(payload, plen);
            if ((uint64_t)actual != checksum) throw std::runtime_error("payload checksum mismatch (corrupt or truncated file)");
        }
        auto rd_bytes = [&](const Json& info, size_t hint = 0) -> std::vector<uint8_t> {
            size_t o = (size_t)info.at("offset").n, len = (size_t)info.at("length").n;
            const uint8_t* p = need(payload, plen, o, len, "buffer");
            if (info.has("compressed") && info.at("compressed").b) {
                return zlib_decompress_buf(p, len, hint);
            }
            return std::vector<uint8_t>(p, p + len);
        };
        auto rd_f16_vec = [&](const Json& info, size_t cnt) -> std::vector<float> {
            std::vector<uint8_t> raw = rd_bytes(info, cnt * 2);
            if (raw.size() != cnt * 2) throw std::runtime_error("f16 length mismatch");
            std::vector<float> out(cnt);
            for (size_t i = 0; i < cnt; ++i) { uint16_t h; memcpy(&h, raw.data() + 2 * i, 2); out[i] = half_to_float(h); }
            return out;
        };
        for (const Json& e : table.a) {
            const std::string name = e.at("name").s;
            if (e.has("kind") && e.at("kind").s == "dense") {
                DenseEntry d; d.dtype = e.at("dtype").s; for (auto& x : e.at("shape").a) d.shape.push_back((int64_t)x.n);
                if (e.has("compressed") && e.at("compressed").b) {
                    auto raw = std::make_shared<std::vector<uint8_t>>(rd_bytes(e));
                    d.owned = raw; d.ptr = raw->data(); d.len = raw->size();
                } else {
                    size_t o = (size_t)e.at("offset").n; d.len = (size_t)e.at("length").n;
                    d.ptr = need(payload, plen, o, d.len, name.c_str());
                }
                dense[name] = std::move(d); continue;
            }
            const std::string kind = e.has("kind") ? e.at("kind").s : "";
            if (kind == "e8_1bpw" || kind == "e8_1bpw_incoherent") {
                auto ee = std::make_shared<E8Entry>();
                ee->in = (int)e.at("in_features").n;
                ee->out = (int)e.at("out_features").n;
                ee->num_blocks = (int)e.at("num_blocks").n;
                std::vector<int8_t> cb_i8(256 * 8, 0);
                int r_idx = 0;
                for (int i = 0; i < 8; ++i)
                    for (int j = i + 1; j < 8; ++j)
                        for (int s1 : {-2, 2})
                            for (int s2 : {-2, 2}) { cb_i8[r_idx * 8 + i] = (int8_t)s1; cb_i8[r_idx * 8 + j] = (int8_t)s2; ++r_idx; }
                for (int mask = 0; mask < 256; ++mask) {
                    int neg = 0; for (int b = 0; b < 8; ++b) neg += (mask >> b) & 1;
                    if (neg % 2 == 0) {
                        for (int b = 0; b < 8; ++b) cb_i8[r_idx * 8 + b] = ((mask >> b) & 1) ? -1 : 1;
                        ++r_idx;
                    }
                }
                ++r_idx; // zero
                for (int b = 0; b < 8; ++b) cb_i8[r_idx++ * 8 + b] = 2;
                for (int b = 0; b < 7; ++b) cb_i8[r_idx++ * 8 + b] = -2;
                ee->cb_i8 = std::move(cb_i8);
                bool is_u4 = e.has("u4_scales") && e.at("u4_scales").b;
                size_t bs_cols = is_u4 ? (size_t)((ee->num_blocks + 1) / 2) : (size_t)ee->num_blocks;
                auto rd_1bpw_shell = [&](const Json& q_info, const Json& bs_info, const Json& ss_info, const Json& sh_info) -> E8Shell {
                    E8Shell sh;
                    size_t nb_tot = (size_t)ee->out * ee->num_blocks;
                    int ng = (ee->num_blocks + 7) / 8;
                    sh.root_idx = rd_bytes(q_info, nb_tot);
                    sh.bs_u8 = rd_bytes(bs_info, (size_t)ee->out * bs_cols);
                    sh.super_scale = rd_f16_vec(ss_info, (size_t)ee->out * ng);
                    sh.scale_h = rd_f16_vec(sh_info, (size_t)ee->out);
                    sh.u4_scales = is_u4;
                    return sh;
                };
                const Json& bufs = e.at("buffers");
                ee->shells.push_back(rd_1bpw_shell(bufs.at("q_int8"), bufs.at("block_scale"), bufs.at("super_scale"), bufs.at("scale_h")));
                ee->scale_g = rd_f16_vec(bufs.at("scale_g"), (size_t)ee->in);
                if (kind == "e8_1bpw_incoherent") {
                    ee->block_dim = e.has("block_dim") ? (int)e.at("block_dim").n : 32;
                    std::vector<uint8_t> sb = rd_bytes(bufs.at("signs_in"), (size_t)ee->in);
                    ee->signs_in.resize(ee->in);
                    for (int i = 0; i < ee->in; ++i) ee->signs_in[i] = (float)(int8_t)sb[i];
                    if (bufs.has("smooth_scales")) ee->smooth_scales = rd_f16_vec(bufs.at("smooth_scales"), (size_t)ee->in);
                }
                if (const Json* es = e.get("extra_shells"); es && es->t == Json::Arr) {
                    for (const Json& sh : es->a) {
                        ee->shells.push_back(rd_1bpw_shell(sh.at("q_data"), sh.at("block_scale"), sh.at("super_scale"), sh.at("scale_h")));
                    }
                }
                if (e.has("has_bias") && e.at("has_bias").b) {
                    ee->bias = rd_f16_vec(e.at("bias_info"), (size_t)ee->out);
                }
                e8[name] = std::move(ee);
                continue;
            }
            if (kind == "e8_polytope" || kind == "e8_incoherent") {
                auto ee = std::make_shared<E8Entry>();
                ee->in = (int)e.at("in_features").n;
                ee->out = (int)e.at("out_features").n;
                ee->num_blocks = (int)e.at("num_blocks").n;
                bool packed4 = e.has("packed_int4") && e.at("packed_int4").b;
                const size_t total_q = (size_t)ee->out * ee->num_blocks * 8;
                auto load_q = [&](E8Shell& sh, const Json& info) {
                    if (packed4) {
                        sh.q_packed4 = rd_bytes(info, total_q / 2);
                        if (sh.q_packed4.size() * 2 != total_q) throw std::runtime_error("packed_int4 E8 size mismatch in " + name);
                    } else {
                        sh.q_int8.resize(total_q);
                        std::vector<uint8_t> raw = rd_bytes(info, total_q);
                        if (raw.size() != total_q) throw std::runtime_error("int8 E8 size mismatch in " + name);
                        memcpy(sh.q_int8.data(), raw.data(), raw.size());
                    }
                };
                bool is_u4 = e.has("u4_scales") && e.at("u4_scales").b;
                size_t bs_cols = is_u4 ? (size_t)((ee->num_blocks + 1) / 2) : (size_t)ee->num_blocks;
                auto load_bs = [&](E8Shell& sh, const Json& bs_info, const Json* ss_info) {
                    size_t nb_tot = (size_t)ee->out * ee->num_blocks;
                    if (ss_info == nullptr) {
                        sh.block_scale = rd_f16_vec(bs_info, nb_tot);
                        return;
                    }
                    int ng = (ee->num_blocks + 7) / 8;
                    sh.bs_u8 = rd_bytes(bs_info, (size_t)ee->out * bs_cols);
                    sh.super_scale = rd_f16_vec(*ss_info, (size_t)ee->out * ng);
                    sh.u4_scales = is_u4;
                };
                const Json& bufs = e.at("buffers");
                E8Shell s0;
                load_q(s0, bufs.at("q_int8"));
                load_bs(s0, bufs.at("block_scale"), bufs.get("super_scale"));
                s0.scale_h = rd_f16_vec(bufs.at("scale_h"), (size_t)ee->out);
                ee->shells.push_back(std::move(s0));
                ee->scale_g = rd_f16_vec(bufs.at("scale_g"), (size_t)ee->in);
                if (kind == "e8_incoherent") {
                    ee->block_dim = e.has("block_dim") ? (int)e.at("block_dim").n : 32;
                    std::vector<uint8_t> sb = rd_bytes(bufs.at("signs_in"), (size_t)ee->in);
                    ee->signs_in.resize(ee->in);
                    for (int i = 0; i < ee->in; ++i) ee->signs_in[i] = (float)(int8_t)sb[i];
                    if (bufs.has("smooth_scales")) ee->smooth_scales = rd_f16_vec(bufs.at("smooth_scales"), (size_t)ee->in);
                }
                if (const Json* es = e.get("extra_shells"); es && es->t == Json::Arr) {
                    for (const Json& sh : es->a) {
                        E8Shell sx;
                        load_q(sx, sh.at("q_data"));
                        load_bs(sx, sh.at("block_scale"), sh.get("super_scale"));
                        sx.scale_h = rd_f16_vec(sh.at("scale_h"), (size_t)ee->out);
                        ee->shells.push_back(std::move(sx));
                    }
                }
                if (e.has("has_bias") && e.at("has_bias").b) {
                    ee->bias = rd_f16_vec(e.at("bias_info"), (size_t)ee->out);
                }
                e8[name] = ee;
                continue;
            }
            if (kind == "leech24_polytope" || kind == "leech24_incoherent") {
                auto ee = std::make_shared<E8Entry>();
                ee->in = (int)e.at("in_features").n;
                ee->out = (int)e.at("out_features").n;
                int nb24 = (int)e.at("num_blocks").n;
                ee->num_blocks = nb24 * 3;  // 24D block = 3 consecutive 8D sub-blocks sharing block_scale
                bool packed4 = e.has("packed_int4") && e.at("packed_int4").b;
                const size_t total_q = (size_t)ee->out * nb24 * 24;
                auto load_q24 = [&](E8Shell& sh, const Json& info) {
                    if (packed4) {
                        sh.q_packed4 = rd_bytes(info, total_q / 2);
                    } else {
                        sh.q_int8.resize(total_q);
                        std::vector<uint8_t> raw = rd_bytes(info, total_q);
                        memcpy(sh.q_int8.data(), raw.data(), raw.size());
                    }
                };
                bool is_u4 = e.has("u4_scales") && e.at("u4_scales").b;
                size_t bs_cols24 = is_u4 ? (size_t)((nb24 + 1) / 2) : (size_t)nb24;
                auto load_bs24 = [&](E8Shell& sh, const Json& bs_info, const Json* ss_info) {
                    if (ss_info == nullptr) {
                        std::vector<float> bs24 = rd_f16_vec(bs_info, (size_t)ee->out * nb24);
                        sh.block_scale.resize((size_t)ee->out * ee->num_blocks);
                        for (size_t i = 0; i < bs24.size(); ++i) {
                            sh.block_scale[3 * i] = bs24[i];
                            sh.block_scale[3 * i + 1] = bs24[i];
                            sh.block_scale[3 * i + 2] = bs24[i];
                        }
                        return;
                    }
                    int ng = (nb24 + 7) / 8;
                    sh.bs_u8 = rd_bytes(bs_info, (size_t)ee->out * bs_cols24);
                    sh.super_scale = rd_f16_vec(*ss_info, (size_t)ee->out * ng);
                    sh.u4_scales = is_u4;
                    sh.is_leech24 = true;
                };
                const Json& bufs = e.at("buffers");
                E8Shell s0;
                load_q24(s0, bufs.at("q_int8"));
                load_bs24(s0, bufs.at("block_scale"), bufs.get("super_scale"));
                s0.scale_h = rd_f16_vec(bufs.at("scale_h"), (size_t)ee->out);
                ee->shells.push_back(std::move(s0));
                ee->scale_g = rd_f16_vec(bufs.at("scale_g"), (size_t)ee->in);
                if (kind == "leech24_incoherent") {
                    ee->block_dim = e.has("block_dim") ? (int)e.at("block_dim").n : 32;
                    std::vector<uint8_t> sb = rd_bytes(bufs.at("signs_in"), (size_t)ee->in);
                    ee->signs_in.resize(ee->in);
                    for (int i = 0; i < ee->in; ++i) ee->signs_in[i] = (float)(int8_t)sb[i];
                    if (bufs.has("smooth_scales")) ee->smooth_scales = rd_f16_vec(bufs.at("smooth_scales"), (size_t)ee->in);
                }
                if (const Json* es = e.get("extra_shells"); es && es->t == Json::Arr) {
                    for (const Json& sh : es->a) {
                        E8Shell sx;
                        load_q24(sx, sh.at("q_data"));
                        load_bs24(sx, sh.at("block_scale"), sh.get("super_scale"));
                        sx.scale_h = rd_f16_vec(sh.at("scale_h"), (size_t)ee->out);
                        ee->shells.push_back(std::move(sx));
                    }
                }
                if (e.has("has_bias") && e.at("has_bias").b) ee->bias = rd_f16_vec(e.at("bias_info"), (size_t)ee->out);
                e8[name] = std::move(ee);
                continue;
            }
            auto s = std::make_shared<SubbitEntry>();
            s->in = (int)e.at("in_features").n; s->out = (int)e.at("out_features").n; s->rank = (int)e.at("rank").n;
            s->words = (s->rank + 31) / 32;
            for (const Json& pi : e.at("paths").a) {
                PathEntry pe;
                std::vector<uint8_t> up = rd_bytes(pi.at("u_packed"), (size_t)s->out * s->words * 4);
                if (up.size() != (size_t)s->out * s->words * 4) throw std::runtime_error("u_packed size mismatch in " + name);
                pe.u.resize(up.size() / 4); memcpy(pe.u.data(), up.data(), up.size());
                std::vector<uint8_t> vp = rd_bytes(pi.at("v_packed"), (size_t)s->in * s->words * 4);
                if (vp.size() != (size_t)s->in * s->words * 4) throw std::runtime_error("v_packed size mismatch in " + name);
                pe.v.resize(vp.size() / 4); memcpy(pe.v.data(), vp.data(), vp.size());
                pe.h = rd_f16_vec(pi.at("scale_h"), (size_t)s->out);
                pe.l = rd_f16_vec(pi.at("scale_l"), (size_t)s->rank);
                pe.g = rd_f16_vec(pi.at("scale_g"), (size_t)s->in);
                s->paths.push_back(std::move(pe));
            }
            if (e.at("has_bias").b) { s->bias = rd_f16_vec(e.at("bias_info"), (size_t)s->out); }
            subbit[name] = s;
        }
    }

    std::vector<int64_t> dense_shape(const std::string& name) const {
        if (dense.count(name + ".__i4shape__")) {
            const DenseEntry& shd = dense.at(name + ".__i4shape__");
            int64_t r = 0, c = 0; memcpy(&r, shd.ptr, 8); memcpy(&c, shd.ptr + 8, 8);
            return {r, c};
        }
        return dense.at(name).shape;
    }

    std::vector<float> dense_f32(const std::string& name) const {
        auto it = dense.find(name); if (it == dense.end()) throw std::runtime_error("dense tensor missing: " + name);
        const DenseEntry& d = it->second; size_t n = 1; for (auto x : d.shape) n *= (size_t)x;
        if (d.dtype == "int8" && dense.count(name + ".__i8scale__")) {
            const DenseEntry& sd = dense.at(name + ".__i8scale__");
            size_t rows = (size_t)d.shape[0], cols = n / rows;
            std::vector<float> r(n);
            for (size_t i = 0; i < rows; ++i) {
                uint16_t hs; memcpy(&hs, sd.ptr + 2 * i, 2); float sc = half_to_float(hs);
                for (size_t j = 0; j < cols; ++j) r[i * cols + j] = (float)(int8_t)d.ptr[i * cols + j] * sc;
            }
            return r;
        }
        if (d.dtype == "uint8" && dense.count(name + ".__i4scale__") && dense.count(name + ".__i4shape__")) {
            const DenseEntry& sd = dense.at(name + ".__i4scale__");
            const DenseEntry& shd = dense.at(name + ".__i4shape__");
            int64_t rows64 = 0, cols64 = 0;
            memcpy(&rows64, shd.ptr, 8); memcpy(&cols64, shd.ptr + 8, 8);
            size_t rows = (size_t)rows64, cols = (size_t)cols64, tot = rows * cols;
            std::vector<float> r(tot);
            for (size_t i = 0; i < rows; ++i) {
                uint16_t hs; memcpy(&hs, sd.ptr + 2 * i, 2); float sc = half_to_float(hs);
                for (size_t j = 0; j < cols; ++j) {
                    size_t idx = i * cols + j;
                    uint8_t byte = d.ptr[idx / 2];
                    int8_t q = (idx % 2 == 0) ? (int8_t)(byte & 0x0Fu) : (int8_t)((byte >> 4) & 0x0Fu);
                    if (q >= 8) q -= 16;
                    r[idx] = (float)q * sc;
                }
            }
            return r;
        }
        std::vector<float> r(n);
        if (d.dtype == "float16") { if (d.len != n * 2) throw std::runtime_error("dense size mismatch " + name);
            for (size_t i = 0; i < n; ++i) { uint16_t h; memcpy(&h, d.ptr + 2 * i, 2); r[i] = half_to_float(h); } }
        else if (d.dtype == "float32") { if (d.len != n * 4) throw std::runtime_error("dense size mismatch " + name); memcpy(r.data(), d.ptr, n * 4); }
        else throw std::runtime_error("unsupported dense dtype " + d.dtype + " for " + name);
        return r;
    }
};

// y = sum_p h_p * ( ((x*g_p) @ V_p) * l_p ) @ U_p^T  (+ bias).   Bit 1 -> +1, bit 0 -> -1; rank index = word*32 + bit.
struct SubbitLinear : Linear {
    std::shared_ptr<SubbitEntry> e;
    explicit SubbitLinear(std::shared_ptr<SubbitEntry> s) : e(std::move(s)) {}
    int in() const override { return e->in; }
    int out() const override { return e->out; }
    void gemv(const float* x, float* y) const override {
        const int W = e->words, R = W * 32;
        // thread_local scratch: no heap allocation per call (was 4 vectors per gemv)
        thread_local std::vector<float> xg, z, zp, zn;
        xg.resize(e->in); z.resize(R); zp.resize(R); zn.resize(R);
        for (int o = 0; o < e->out; ++o) y[o] = e->bias.empty() ? 0.f : e->bias[o];
        for (const PathEntry& p : e->paths) {
            for (int i = 0; i < e->in; ++i) xg[i] = x[i] * p.g[i];
            std::fill(z.begin(), z.end(), 0.f);
            for (int i = 0; i < e->in; ++i) {
                const uint32_t* vb = &p.v[(size_t)i * W]; const float a = xg[i];
#if defined(__AVX512F__)
                const __m512 pos = _mm512_set1_ps(a), neg = _mm512_set1_ps(-a);
                for (int w = 0; w < W; ++w) {
                    const uint32_t bits = vb[w]; float* zc = &z[(size_t)w * 32];
                    _mm512_storeu_ps(zc, _mm512_add_ps(_mm512_loadu_ps(zc), _mm512_mask_blend_ps((__mmask16)(bits & 0xFFFF), neg, pos)));
                    _mm512_storeu_ps(zc + 16, _mm512_add_ps(_mm512_loadu_ps(zc + 16), _mm512_mask_blend_ps((__mmask16)(bits >> 16), neg, pos)));
                }
#else
                for (int w = 0; w < W; ++w) for (int b = 0; b < 32; ++b) z[(size_t)w * 32 + b] += ((vb[w] >> b) & 1u) ? a : -a;
#endif
            }
            for (int r = 0; r < R; ++r) { float zl = r < e->rank ? z[r] * p.l[r] : 0.f; zp[r] = zl; zn[r] = -zl; }
            for (int o = 0; o < e->out; ++o) {
                const uint32_t* ub = &p.u[(size_t)o * W];
                float s = 0.f;
#if defined(__AVX512F__)
                __m512 acc = _mm512_setzero_ps();  // one horizontal reduction per output row instead of one per 32 ranks
                for (int w = 0; w < W; ++w) {
                    const uint32_t bits = ub[w]; const float* pp = &zp[(size_t)w * 32]; const float* nn = &zn[(size_t)w * 32];
                    acc = _mm512_add_ps(acc, _mm512_mask_blend_ps((__mmask16)(bits & 0xFFFF), _mm512_loadu_ps(nn), _mm512_loadu_ps(pp)));
                    acc = _mm512_add_ps(acc, _mm512_mask_blend_ps((__mmask16)(bits >> 16), _mm512_loadu_ps(nn + 16), _mm512_loadu_ps(pp + 16)));
                }
                s = _mm512_reduce_add_ps(acc);
#else
                for (int w = 0; w < W; ++w) for (int b = 0; b < 32; ++b) s += ((ub[w] >> b) & 1u) ? zp[(size_t)w * 32 + b] : zn[(size_t)w * 32 + b];
#endif
                y[o] += s * p.h[o];
            }
        }
    }
};

struct RowPool {
    int n_workers = 1;
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    std::function<void(int, int)> task;
    int total_rows = 0;
    uint64_t gen = 0;
    int active = 0;
    bool stop = false;

    RowPool() {
        int hw = std::max(1, (int)std::thread::hardware_concurrency());
        n_workers = std::min(8, hw);
        for (int t = 1; t < n_workers; ++t) {
            workers.emplace_back([this, t]() {
                uint64_t seen = 0;
                for (;;) {
                    std::function<void(int, int)> fn;
                    int rows = 0;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_work.wait(lk, [&]() { return stop || gen != seen; });
                        if (stop) return;
                        seen = gen;
                        fn = task;
                        rows = total_rows;
                    }
                    int chunk = (rows + n_workers - 1) / n_workers;
                    int r0 = t * chunk;
                    int r1 = std::min(rows, r0 + chunk);
                    if (r0 < r1) fn(r0, r1);
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (--active == 0) cv_done.notify_one();
                    }
                }
            });
        }
    }
    ~RowPool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            cv_work.notify_all();
        }
        for (auto& w : workers) w.join();
    }
    template <class Fn>
    void parallel_for(int rows, Fn&& fn) {
        if (n_workers <= 1) { fn(0, rows); return; }
        {
            std::lock_guard<std::mutex> lk(mu);
            task = std::function<void(int, int)>(fn);
            total_rows = rows;
            active = n_workers - 1;
            ++gen;
            cv_work.notify_all();
        }
        int chunk = (rows + n_workers - 1) / n_workers;
        int r1 = std::min(rows, chunk);
        if (0 < r1) fn(0, r1);
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return active == 0; });
    }
};

inline RowPool& global_row_pool() {
    static RowPool pool;
    return pool;
}

struct E8Linear : Linear {
    std::shared_ptr<E8Entry> e;
    explicit E8Linear(std::shared_ptr<E8Entry> entry) : e(std::move(entry)) {}
    int in() const override { return e->in; }
    int out() const override { return e->out; }
    void gemv(const float* x, float* y) const override {
        thread_local std::vector<float> tmp, x_rot;
        tmp.resize(e->out);
        const float* x_in = x;
        if (e->block_dim > 0) {
            x_rot.assign(x, x + e->in);
            if (!e->smooth_scales.empty()) {
                for (int i = 0; i < e->in; ++i) x_rot[i] /= e->smooth_scales[i];
            }
            if (!e->signs_in.empty()) {
                for (int i = 0; i < e->in; ++i) x_rot[i] *= e->signs_in[i];
            }
            const int bd = e->block_dim;
            const float inv_sqrt_bd = 1.0f / std::sqrt((float)bd);
            const int n_full = (e->in / bd) * bd;
            for (int base = 0; base < n_full; base += bd) {
                for (int h = 1; h < bd; h <<= 1) {
                    for (int i = 0; i < bd; i += (h << 1)) {
                        for (int j = 0; j < h; ++j) {
                            float u = x_rot[base + i + j];
                            float v = x_rot[base + i + j + h];
                            x_rot[base + i + j] = u + v;
                            x_rot[base + i + j + h] = u - v;
                        }
                    }
                }
                for (int i = 0; i < bd; ++i) x_rot[base + i] *= inv_sqrt_bd;
            }
            x_in = x_rot.data();
        }
        for (int o = 0; o < e->out; ++o) y[o] = e->bias.empty() ? 0.f : e->bias[o];
        const bool use_mt = (e->out >= 512 && (size_t)e->out * e->num_blocks >= 65536);
        auto run_rows = [&](auto&& fn) {
            if (!use_mt) { fn(0, e->out); return; }
            global_row_pool().parallel_for(e->out, fn);
        };

        thread_local std::vector<float> x_g;
        const int padded_in = e->num_blocks * 8;
        x_g.assign(padded_in, 0.0f);
        for (int k = 0; k < e->in; ++k) x_g[k] = x_in[k] * e->scale_g[k];
        const float* xg_ptr = x_g.data();

        for (const auto& sh : e->shells) {
            if (!sh.root_idx.empty()) {
                const int nb = e->num_blocks;
                const int ng = (nb + 7) / 8;
                const size_t bs_cols = sh.u4_scales ? (size_t)((nb + 1) / 2) : (size_t)nb;
                const int8_t* cb = e->cb_i8.data();
                run_rows([&, xg_ptr](int r0, int r1) {
                    for (int r = r0; r < r1; ++r) {
                        float row_acc = 0.0f;
                        const uint8_t* r_row = sh.root_idx.data() + (size_t)r * nb;
                        const uint8_t* b_row = sh.bs_u8.data() + (size_t)r * bs_cols;
                        const float* ss_row = sh.super_scale.data() + (size_t)r * ng;
                        for (int b = 0; b < nb; ++b) {
                            const int8_t* cw = cb + (size_t)r_row[b] * 8;
                            int k0 = b * 8;
                            int kend = std::min(e->in, k0 + 8);
                            float dot = 0.0f;
                            for (int k = k0; k < kend; ++k) {
                                dot += xg_ptr[k] * (float)cw[k - k0];
                            }
                            float bs_norm = sh.u4_scales
                                ? (float)((b_row[b / 2] >> ((b & 1) * 4)) & 0xF) / 15.0f
                                : (float)b_row[b] / 255.0f;
                            row_acc += dot * (bs_norm * ss_row[b / 8]);
                        }
                        y[r] += row_acc * 0.5f * sh.scale_h[r];
                    }
                });
                continue;
            }
            float* tmp_ptr = tmp.data();
            const bool packed_bs = (!sh.bs_u8.empty() && !sh.super_scale.empty());
            if (!sh.q_packed4.empty()) {
                const int scale_mode = !packed_bs ? 0
                    : (sh.is_leech24 ? (sh.u4_scales ? 4 : 3) : (sh.u4_scales ? 2 : 1));
                const int nb24 = e->num_blocks / 3;
                const int ng = (scale_mode >= 3) ? ((nb24 + 7) / 8) : ((e->num_blocks + 7) / 8);
                const size_t bs_cols = (scale_mode == 1) ? (size_t)e->num_blocks
                    : (scale_mode == 2) ? (size_t)((e->num_blocks + 1) / 2)
                    : (scale_mode == 3) ? (size_t)nb24
                    : (scale_mode == 4) ? (size_t)((nb24 + 1) / 2) : 0;
                run_rows([&, tmp_ptr](int r0, int r1) {
                    weft::e8_polytope_packed4_scaled_forward(
                        sh.q_packed4.data() + (size_t)r0 * e->num_blocks * 4,
                        packed_bs ? nullptr : (sh.block_scale.data() + (size_t)r0 * e->num_blocks),
                        packed_bs ? (sh.bs_u8.data() + (size_t)r0 * bs_cols) : nullptr,
                        packed_bs ? (sh.super_scale.data() + (size_t)r0 * ng) : nullptr,
                        scale_mode,
                        sh.scale_h.data() + r0,
                        xg_ptr,
                        nullptr,
                        r1 - r0,
                        e->in,
                        e->num_blocks,
                        tmp_ptr + r0);
                });
                for (int o = 0; o < e->out; ++o) y[o] += tmp[o];
                continue;
            }
            run_rows([&, tmp_ptr](int r0, int r1) {
                const float* bs_ptr = sh.block_scale.data() + (size_t)r0 * e->num_blocks;
                thread_local std::vector<float> row_bs;
                if (packed_bs) {
                    int nr = r1 - r0;
                    row_bs.resize((size_t)nr * e->num_blocks);
                    if (sh.is_leech24) {
                        const int nb24 = e->num_blocks / 3;
                        const int ng = (nb24 + 7) / 8;
                        const size_t bs_cols = sh.u4_scales ? (size_t)((nb24 + 1) / 2) : (size_t)nb24;
                        for (int lr = 0; lr < nr; ++lr) {
                            int r = r0 + lr;
                            for (int b = 0; b < nb24; ++b) {
                                float bs_norm = sh.u4_scales
                                    ? (float)((sh.bs_u8[(size_t)r * bs_cols + (b / 2)] >> ((b & 1) * 4)) & 0xF) / 15.0f
                                    : (float)sh.bs_u8[(size_t)r * nb24 + b] / 255.0f;
                                float v = bs_norm * sh.super_scale[(size_t)r * ng + (b / 8)];
                                size_t dst = ((size_t)lr * nb24 + b) * 3;
                                row_bs[dst] = v; row_bs[dst + 1] = v; row_bs[dst + 2] = v;
                            }
                        }
                    } else if (sh.u4_scales) {
                        const int ng = (e->num_blocks + 7) / 8;
                        const size_t bs_cols = (size_t)((e->num_blocks + 1) / 2);
                        for (int lr = 0; lr < nr; ++lr) {
                            int r = r0 + lr;
                            for (int b = 0; b < e->num_blocks; ++b) {
                                uint8_t bv = sh.bs_u8[(size_t)r * bs_cols + (b / 2)];
                                row_bs[(size_t)lr * e->num_blocks + b] = ((float)((bv >> ((b & 1) * 4)) & 0xF) / 15.0f) * sh.super_scale[(size_t)r * ng + (b / 8)];
                            }
                        }
                    } else {
                        const int ng = (e->num_blocks + 7) / 8;
                        for (int lr = 0; lr < nr; ++lr) {
                            int r = r0 + lr;
                            for (int b = 0; b < e->num_blocks; ++b) {
                                row_bs[(size_t)lr * e->num_blocks + b] = ((float)sh.bs_u8[(size_t)r * e->num_blocks + b] / 255.0f) * sh.super_scale[(size_t)r * ng + (b / 8)];
                            }
                        }
                    }
                    bs_ptr = row_bs.data();
                }
                if (!sh.q_packed4.empty()) {
                    weft::e8_polytope_packed4_forward(
                        sh.q_packed4.data() + (size_t)r0 * e->num_blocks * 4,
                        bs_ptr,
                        sh.scale_h.data() + r0,
                        xg_ptr,
                        nullptr,
                        r1 - r0,
                        e->in,
                        e->num_blocks,
                        tmp_ptr + r0);
                } else {
                    weft::e8_polytope_linear_forward(
                        sh.q_int8.data() + (size_t)r0 * e->num_blocks * 8,
                        bs_ptr,
                        sh.scale_h.data() + r0,
                        e->scale_g.data(),
                        x_in,
                        nullptr,
                        r1 - r0,
                        e->in,
                        e->num_blocks,
                        tmp_ptr + r0);
                }
            });
            for (int o = 0; o < e->out; ++o) y[o] += tmp[o];
        }
    }
};

}  // namespace weft_lf
