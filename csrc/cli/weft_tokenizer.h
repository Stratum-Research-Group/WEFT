// O11 option B, step 4: C++ tokenizer for HF tokenizer.json (BPE). Verified against the `tokenizers` library by
// tests/test_tokenizer_cpp.py and scripts/check_tokenizer_parity.py.
// Supported: byte-level BPE (GPT-2, Qwen, Llama 3 style Split regexes), SentencePiece-style BPE with byte fallback
// (Gemma style: Replace " "->"▁", Split on " " MergedWithPrevious), Metaspace, added/special tokens, ignore_merges,
// TemplateProcessing bos/eos. Anything else throws at load time ("unsupported ..."): it never guesses.
// NFC normalizers are applied for real (weft_nfc.h, tables from Python's unicodedata); NFKC/NFD/NFKD are rejected at load.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>
#include <fstream>
#include <sstream>
#include "weft_container.h"       // Json + JsonParser
#include "weft_unicode_tables.h"
#include "weft_nfc.h"

namespace weft_tok {
using weft_lf::Json;
using weft_lf::JsonParser;

inline bool in_ranges(uint32_t cp, const uint32_t (*r)[2], int n) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) { int mid = (lo + hi) / 2; if (cp < r[mid][0]) hi = mid - 1; else if (cp > r[mid][1]) lo = mid + 1; else return true; }
    return false;
}
inline bool is_L(uint32_t c) { return in_ranges(c, kRangeL, kRangeLCount); }
inline bool is_N(uint32_t c) { return in_ranges(c, kRangeN, kRangeNCount); }
inline bool is_S(uint32_t c) { return in_ranges(c, kRangeS, kRangeSCount); }

// UTF-8 text as code points with byte offsets
struct Text {
    std::string s; std::vector<uint32_t> cp; std::vector<size_t> off;  // off has size cp.size()+1
    explicit Text(const std::string& str) : s(str) {
        size_t i = 0;
        while (i < s.size()) {
            unsigned char c = s[i]; uint32_t v; int n;
            if (c < 0x80) { v = c; n = 1; } else if ((c >> 5) == 6) { v = c & 31; n = 2; } else if ((c >> 4) == 14) { v = c & 15; n = 3; }
            else if ((c >> 3) == 30) { v = c & 7; n = 4; } else { v = 0xFFFD; n = 1; }
            if (i + n > s.size()) { v = 0xFFFD; n = 1; }
            else for (int k = 1; k < n; ++k) v = (v << 6) | (s[i + k] & 63);
            off.push_back(i); cp.push_back(v); i += n;
        }
        off.push_back(s.size());
    }
    size_t n() const { return cp.size(); }
};

inline std::string utf8(uint32_t v) {
    std::string r;
    if (v < 0x80) r += (char)v; else if (v < 0x800) { r += (char)(0xC0 | (v >> 6)); r += (char)(0x80 | (v & 63)); }
    else if (v < 0x10000) { r += (char)(0xE0 | (v >> 12)); r += (char)(0x80 | ((v >> 6) & 63)); r += (char)(0x80 | (v & 63)); }
    else { r += (char)(0xF0 | (v >> 18)); r += (char)(0x80 | ((v >> 12) & 63)); r += (char)(0x80 | ((v >> 6) & 63)); r += (char)(0x80 | (v & 63)); }
    return r;
}

// GPT-2 / GPT-4 (cl100k, Qwen, Llama 3) pre-tokenizer patterns, hand-matched. style 2 = GPT-2, 4 = GPT-4 family.
struct Splitter {
    int style = 4; int max_digits = 1;  // GPT-4 family: \p{N} (Qwen) or \p{N}{1,3} (Llama 3)
    static bool nl(uint32_t c) { return c == '\r' || c == '\n'; }
    static bool lower_eq(uint32_t c, char x) { return c == (uint32_t)x || c == (uint32_t)(x - 32); }
    size_t contraction(const Text& t, size_t i) const {
        if (t.cp[i] != '\'' || i + 1 >= t.n()) return 0;
        auto ch = [&](size_t k, char x) { return k < t.n() && (style == 4 ? lower_eq(t.cp[k], x) : t.cp[k] == (uint32_t)x); };
        if (ch(i + 1, 's') || ch(i + 1, 't') || ch(i + 1, 'm') || ch(i + 1, 'd')) return 2;
        if ((ch(i + 1, 'r') && ch(i + 2, 'e')) || (ch(i + 1, 'v') && ch(i + 2, 'e')) || (ch(i + 1, 'l') && ch(i + 2, 'l'))) return 3;
        return 0;
    }
    size_t match(const Text& t, size_t i) const {
        const size_t n = t.n(); const uint32_t c = t.cp[i];
        if (size_t k = contraction(t, i)) return k;
        auto notLNS = [&](uint32_t x) { return !is_S(x) && !is_L(x) && !is_N(x); };
        if (style == 2) {
            size_t j = i + ((c == ' ') ? 1 : 0);
            if (j < n && is_L(t.cp[j])) { while (j < n && is_L(t.cp[j])) ++j; return j - i; }
            if (j < n && is_N(t.cp[j])) { while (j < n && is_N(t.cp[j])) ++j; return j - i; }
            if (j < n && notLNS(t.cp[j])) { while (j < n && notLNS(t.cp[j])) ++j; return j - i; }
        } else {
            // [^\r\n\p{L}\p{N}]?\p{L}+
            if (!nl(c) && !is_N(c) && i + 1 < n && is_L(t.cp[i + 1]) && !is_L(c)) { size_t j = i + 1; while (j < n && is_L(t.cp[j])) ++j; return j - i; }
            if (is_L(c)) { size_t j = i; while (j < n && is_L(t.cp[j])) ++j; return j - i; }
            // \p{N}{1,max}
            if (is_N(c)) { size_t j = i; while (j < n && is_N(t.cp[j]) && (int)(j - i) < max_digits) ++j; return j - i; }
            // ` ?[^\s\p{L}\p{N}]+[\r\n]*`
            { size_t j = i + ((c == ' ') ? 1 : 0);
              if (j < n && notLNS(t.cp[j])) { while (j < n && notLNS(t.cp[j])) ++j; while (j < n && nl(t.cp[j])) ++j; return j - i; } }
        }
        // \s*[\r\n]+  (style 4 only)
        size_t e = i; while (e < n && is_S(t.cp[e])) ++e;
        if (style == 4 && e > i) { size_t last = 0; bool f = false; for (size_t k = i; k < e; ++k) if (nl(t.cp[k])) { last = k; f = true; } if (f) return last + 1 - i; }
        // \s+(?!\S)
        if (e > i) { if (e == n) return e - i; if (e - i > 1) return e - i - 1; return 1; }
        return 1;  // unreachable for valid input; consume one cp so we always progress
    }
    std::vector<std::string> split(const std::string& s) const {
        Text t(s); std::vector<std::string> out; size_t i = 0;
        while (i < t.n()) { size_t k = match(t, i); if (k == 0) k = 1; out.push_back(s.substr(t.off[i], t.off[i + k] - t.off[i])); i += k; }
        return out;
    }
};

struct AddedToken { std::string content; int id; bool special, normalized; bool lstrip = false, rstrip = false; };

// Unicode White_Space (Rust char::is_whitespace), used by added-token lstrip/rstrip. Returns the byte length of the whitespace char at s[i], or 0.
inline size_t ws_len_at(const std::string& s, size_t i) {
    unsigned char c = s[i];
    if (c == ' ' || (c >= 9 && c <= 13)) return 1;
    if (c < 0x80) return 0;
    size_t n = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : 2; if (i + n > s.size()) return 0;
    uint32_t cp = c >= 0xF0 ? (c & 7) : c >= 0xE0 ? (c & 15) : (c & 31);
    for (size_t k = 1; k < n; ++k) cp = (cp << 6) | ((unsigned char)s[i + k] & 63);
    if (cp == 0x85 || cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000) return n;
    return 0;
}

struct Stage {  // one pre-tokenizer stage
    enum K { SplitRegex, SplitString, ByteLevel, Metaspace } k;
    Splitter sp; std::string delim; std::string behavior;       // splits
    std::string repl; std::string scheme; bool split = true;    // metaspace
    bool byte_regex = false;
};

class Tokenizer {
  public:
    std::vector<std::string> id_to_tok; std::unordered_map<std::string, int> tok_to_id;
    std::unordered_map<uint64_t, std::pair<int, int>> merges;  // (idA<<32|idB) -> (rank, merged id)
    std::vector<AddedToken> added; std::vector<bool> is_special;
    std::vector<Stage> pre; bool byte_level = false, byte_fallback = false, ignore_merges = false;
    int unk_id = -1; bool fuse_unk = false;
    std::vector<std::pair<std::string, std::string>> norm_replace; std::string norm_prepend; bool has_prepend = false, nfc_norm = false;
    std::vector<int> bos_prefix, eos_suffix;
    // chat template inputs
    std::string chat_template, bos_token, eos_token;
    mutable std::unordered_map<std::string, std::vector<int>> cache;
    uint32_t b2u[256]; std::unordered_map<uint32_t, int> u2b;

    static std::string slurp(const std::string& p) { std::ifstream f(p, std::ios::binary); if (!f) throw std::runtime_error("cannot open " + p); std::stringstream ss; ss << f.rdbuf(); return ss.str(); }
    static std::string tok_str(const Json& j) { if (j.t == Json::Str) return j.s; if (j.t == Json::Obj && j.has("content")) return j.at("content").s; return ""; }

    // path: a directory with tokenizer.json (+ tokenizer_config.json) or the tokenizer.json file itself
    void load(const std::string& path) {
        std::string dir = path, tj = path;
        if (path.size() < 5 || path.compare(path.size() - 5, 5, ".json") != 0) tj = path + "/tokenizer.json"; else dir = path.substr(0, path.find_last_of('/') == std::string::npos ? 0 : path.find_last_of('/'));
        std::string raw = slurp(tj); Json j = JsonParser(raw.data(), raw.size()).parse(); raw.clear(); raw.shrink_to_fit();
        { int n = 0; for (int b = 33; b <= 126; ++b) b2u[b] = b; for (int b = 161; b <= 172; ++b) b2u[b] = b; for (int b = 174; b <= 255; ++b) b2u[b] = b;
          for (int b = 0; b < 256; ++b) if (!((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255))) b2u[b] = 256 + n++;
          for (int b = 0; b < 256; ++b) u2b[b2u[b]] = b; }
        const Json& m = j.at("model");
        if (m.at("type").s != "BPE") throw std::runtime_error("unsupported tokenizer model type " + m.at("type").s + " (only BPE)");
        if (m.has("dropout") && m.at("dropout").t == Json::Num && m.at("dropout").n > 0) throw std::runtime_error("unsupported: BPE dropout");
        for (const char* k : {"continuing_subword_prefix", "end_of_word_suffix"}) if (m.has(k) && m.at(k).t == Json::Str && !m.at(k).s.empty()) throw std::runtime_error(std::string("unsupported: ") + k);
        byte_fallback = m.has("byte_fallback") && m.at("byte_fallback").b; ignore_merges = m.has("ignore_merges") && m.at("ignore_merges").b;
        fuse_unk = m.has("fuse_unk") && m.at("fuse_unk").b;
        int maxid = -1; for (auto& kv : m.at("vocab").o) maxid = std::max(maxid, (int)kv.second.n);
        for (auto& a : j.at("added_tokens").a) maxid = std::max(maxid, (int)a.at("id").n);
        id_to_tok.assign(maxid + 1, ""); is_special.assign(maxid + 1, false);
        for (auto& kv : m.at("vocab").o) { int id = (int)kv.second.n; id_to_tok[id] = kv.first; tok_to_id[kv.first] = id; }
        for (auto& a : j.at("added_tokens").a) {
            AddedToken t{a.at("content").s, (int)a.at("id").n, a.at("special").b, a.has("normalized") && a.at("normalized").b};
            t.lstrip = a.has("lstrip") && a.at("lstrip").b; t.rstrip = a.has("rstrip") && a.at("rstrip").b;
            added.push_back(t); id_to_tok[t.id] = t.content; if (!tok_to_id.count(t.content)) tok_to_id[t.content] = t.id; is_special[t.id] = t.special;
        }
        if (m.has("unk_token") && m.at("unk_token").t == Json::Str) { auto it = tok_to_id.find(m.at("unk_token").s); if (it != tok_to_id.end()) unk_id = it->second; }
        int rank = 0;
        for (auto& mg : m.at("merges").a) {
            std::string a, b;
            if (mg.t == Json::Str) { size_t sp = mg.s.find(' '); a = mg.s.substr(0, sp); b = mg.s.substr(sp + 1); } else { a = mg.a[0].s; b = mg.a[1].s; }
            auto ia = tok_to_id.find(a), ib = tok_to_id.find(b), im = tok_to_id.find(a + b);
            if (ia == tok_to_id.end() || ib == tok_to_id.end() || im == tok_to_id.end()) { ++rank; continue; }
            merges.emplace(((uint64_t)ia->second << 32) | (uint32_t)ib->second, std::make_pair(rank, im->second)); ++rank;
        }
        parse_normalizer(j.at("normalizer"));
        parse_pre(j.at("pre_tokenizer"));
        if (!byte_level && !pre_has_metaspace() && !byte_fallback) throw std::runtime_error("unsupported: BPE without ByteLevel/Metaspace/byte_fallback");
        parse_post(j.at("post_processor"));
        { const Json& d = j.at("decoder"); std::string ds = dump_types(d);
          if (ds.find("WordPiece") != std::string::npos) throw std::runtime_error("unsupported decoder: " + ds);
          parse_strip(d); }
        // tokenizer_config.json: chat template and special token strings
        try { std::string cfgraw = slurp(dir + "/tokenizer_config.json"); Json c = JsonParser(cfgraw.data(), cfgraw.size()).parse();
            if (const Json* ct = c.get("chat_template")) { if (ct->t == Json::Str) chat_template = ct->s; else if (ct->t == Json::Arr) for (auto& x : ct->a) if (x.has("name") && x.at("name").s == "default") chat_template = x.at("template").s; }
            // transformers' LlamaTokenizer with legacy:false replaces the file's Prepend+Replace normalizer by Metaspace(prepend_scheme=first, split=false)
            // (Phi-3). That is what transformers serves, and it differs from the raw file at leading whitespace and after special tokens.
            if (const Json* lg = c.get("legacy"); lg && lg->t == Json::Bool && !lg->b && has_prepend && norm_prepend == "\xe2\x96\x81" && pre.empty() && norm_replace.size() == 1
                && norm_replace[0].first == " " && norm_replace[0].second == "\xe2\x96\x81" && !byte_level) {
                has_prepend = false; norm_replace.clear();
                Stage ms; ms.k = Stage::Metaspace; ms.repl = "\xe2\x96\x81"; ms.scheme = "first"; ms.split = false; pre.push_back(ms);
            }
            if (const Json* b = c.get("bos_token")) bos_token = tok_str(*b); if (const Json* e = c.get("eos_token")) eos_token = tok_str(*e);
        } catch (const std::exception&) { /* no config: text encode/decode still work */ }
        if (chat_template.empty()) {
            try { chat_template = slurp(dir + "/chat_template.jinja"); } catch (const std::exception&) {}
        }
    }

    int strip_start = 0;  // decoder Strip{content:" ", start:n, stop:0}: drop up to n leading spaces from the decoded text (Llama-2/Mistral/Phi-3)
    void parse_strip(const Json& d) {
        if (d.t == Json::Obj) {
            if (d.has("type") && d.at("type").s == "Strip") {
                if (d.at("content").s != " " || (int)d.at("stop").n != 0) throw std::runtime_error("unsupported decoder: Strip other than leading single spaces");
                strip_start += (int)d.at("start").n;
            }
            for (auto& kv : d.o) if (kv.second.t == Json::Arr || kv.second.t == Json::Obj) parse_strip(kv.second);
        } else if (d.t == Json::Arr) for (auto& x : d.a) parse_strip(x);
    }
    static std::string dump_types(const Json& j) { std::string r; if (j.t == Json::Obj) { if (j.has("type")) r += j.at("type").s + ";"; for (auto& kv : j.o) r += dump_types(kv.second); } else if (j.t == Json::Arr) for (auto& x : j.a) r += dump_types(x); return r; }
    bool pre_has_metaspace() const { for (auto& s : pre) if (s.k == Stage::Metaspace) return true; return false; }

    void parse_normalizer(const Json& n) {
        if (n.t == Json::Null) return;
        const std::string ty = n.at("type").s;
        if (ty == "Sequence") { for (auto& x : n.at("normalizers").a) parse_normalizer(x); }
        else if (ty == "NFC") nfc_norm = true;
        else if (ty == "Replace") { const Json& p = n.at("pattern"); if (!p.has("String")) throw std::runtime_error("unsupported: Replace with regex"); norm_replace.emplace_back(p.at("String").s, n.at("content").s); }
        else if (ty == "Prepend") { has_prepend = true; norm_prepend = n.at("prepend").s; }
        else throw std::runtime_error("unsupported normalizer " + ty);
    }
    void parse_pre(const Json& p) {
        if (p.t == Json::Null) return;
        const std::string ty = p.at("type").s;
        if (ty == "Sequence") { for (auto& x : p.at("pretokenizers").a) parse_pre(x); return; }
        Stage s;
        if (ty == "Split") {
            s.behavior = p.at("behavior").s;
            if (p.at("invert").b) throw std::runtime_error("unsupported: Split invert");
            const Json& pat = p.at("pattern");
            if (pat.has("Regex")) {
                s.k = Stage::SplitRegex; set_style(s.sp, pat.at("Regex").s);
                if (s.behavior != "Isolated") throw std::runtime_error("unsupported Split behavior with regex: " + s.behavior);
            } else { s.k = Stage::SplitString; s.delim = pat.at("String").s;
                if (s.behavior != "MergedWithPrevious" && s.behavior != "Isolated") throw std::runtime_error("unsupported Split behavior: " + s.behavior); }
        } else if (ty == "ByteLevel") {
            if (p.at("add_prefix_space").b) throw std::runtime_error("unsupported: ByteLevel add_prefix_space");
            byte_level = true; s.k = Stage::ByteLevel;
            if (p.at("use_regex").b) { Stage r; r.k = Stage::SplitRegex; r.sp.style = 2; r.behavior = "Isolated"; pre.push_back(r); }
        } else if (ty == "Metaspace") {
            s.k = Stage::Metaspace; s.repl = p.has("replacement") ? p.at("replacement").s : "\xe2\x96\x81";
            s.scheme = p.has("prepend_scheme") ? p.at("prepend_scheme").s : "always"; s.split = !p.has("split") || p.at("split").b;
        } else throw std::runtime_error("unsupported pre_tokenizer " + ty);
        pre.push_back(s);
    }
    static void set_style(Splitter& sp, const std::string& re) {
        if (re.rfind("(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}", 0) == 0) {
            sp.style = 4; sp.max_digits = (re.find("\\p{N}{1,3}") != std::string::npos) ? 3 : 1;
            const std::string tail = " ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
            if (re.size() < tail.size() || re.compare(re.size() - tail.size(), tail.size(), tail) != 0) throw std::runtime_error("unsupported Split regex (tail differs): " + re);
        } else if (re == "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+") sp.style = 2;
        else throw std::runtime_error("unsupported Split regex (not a known GPT-2/GPT-4 family pattern): " + re);
    }
    void parse_post(const Json& p) {
        if (p.t == Json::Null) return;
        const std::string ty = p.at("type").s;
        if (ty == "Sequence") { for (auto& x : p.at("processors").a) parse_post(x); return; }
        if (ty == "ByteLevel") return;
        if (ty != "TemplateProcessing") throw std::runtime_error("unsupported post_processor " + ty);
        bool after = false;
        for (auto& it : p.at("single").a) {
            if (it.has("Sequence")) { after = true; continue; }
            const std::string name = it.at("SpecialToken").at("id").s;
            for (auto& id : p.at("special_tokens").at(name).at("ids").a) (after ? eos_suffix : bos_prefix).push_back((int)id.n);
        }
    }

    // --- encoding ---
    std::vector<int> bpe_word(const std::string& word) const {
        auto c = cache.find(word); if (c != cache.end()) return c->second;
        std::vector<int> ids;
        if (ignore_merges) { auto it = tok_to_id.find(byte_level ? to_bytelevel(word) : word); if (it != tok_to_id.end()) { ids.push_back(it->second); return cache[word] = ids; } }
        std::vector<int> sym;
        if (byte_level) { for (unsigned char b : word) sym.push_back(tok_to_id.at(utf8(b2u[b]))); }
        else {
            Text t(word);
            for (size_t i = 0; i < t.n(); ++i) {
                std::string ch = word.substr(t.off[i], t.off[i + 1] - t.off[i]); auto it = tok_to_id.find(ch);
                if (it != tok_to_id.end()) { sym.push_back(it->second); continue; }
                if (byte_fallback) { bool ok = true; std::vector<int> bs;
                    for (unsigned char b : ch) { char buf[8]; snprintf(buf, 8, "<0x%02X>", b); auto bi = tok_to_id.find(buf); if (bi == tok_to_id.end()) { ok = false; break; } bs.push_back(bi->second); }
                    if (ok) { for (int x : bs) sym.push_back(-2 - x); continue; } }  // negative = final byte token, not mergeable
                if (unk_id < 0) throw std::runtime_error("character not in vocab and no unk token");
                if (fuse_unk && !sym.empty() && sym.back() == -2 - unk_id) continue;
                sym.push_back(-2 - unk_id);
            }
        }
        for (;;) {
            int best = -1, bi = -1, bm = -1;
            for (size_t i = 0; i + 1 < sym.size(); ++i) {
                if (sym[i] < 0 || sym[i + 1] < 0) continue;
                auto it = merges.find(((uint64_t)sym[i] << 32) | (uint32_t)sym[i + 1]);
                if (it != merges.end() && (best < 0 || it->second.first < best)) { best = it->second.first; bi = (int)i; bm = it->second.second; }
            }
            if (bi < 0) break;
            sym[bi] = bm; sym.erase(sym.begin() + bi + 1);
        }
        for (int s : sym) ids.push_back(s < 0 ? -2 - s : s);
        return cache[word] = ids;
    }
    std::string to_bytelevel(const std::string& w) const { std::string r; for (unsigned char b : w) r += utf8(b2u[b]); return r; }

    std::string normalize(const std::string& s) const {
        std::string r = s;
        if (nfc_norm && std::any_of(r.begin(), r.end(), [](unsigned char c) { return c >= 0x80; })) {
            Text t(r); std::string o; for (uint32_t c : nfc(t.cp)) o += utf8(c); r = o; }
        for (auto& pr : norm_replace) { std::string o; size_t i = 0; while (i < r.size()) { if (!pr.first.empty() && r.compare(i, pr.first.size(), pr.first) == 0) { o += pr.second; i += pr.first.size(); } else o += r[i++]; } r = o; }
        if (has_prepend) r = norm_prepend + r;
        return r;
    }
    std::vector<std::string> pretokenize(const std::string& s, bool first_section) const {
        std::vector<std::string> pieces{s};
        for (const Stage& st : pre) {
            std::vector<std::string> out;
            for (auto& p : pieces) {
                if (p.empty()) continue;
                if (st.k == Stage::SplitRegex) { for (auto& x : st.sp.split(p)) out.push_back(x); }
                else if (st.k == Stage::SplitString) {
                    size_t i = 0, start = 0;
                    while (i < p.size()) { if (!st.delim.empty() && p.compare(i, st.delim.size(), st.delim) == 0) {
                            if (st.behavior == "MergedWithPrevious") { out.push_back(p.substr(start, i + st.delim.size() - start)); start = i + st.delim.size(); }
                            else { if (i > start) out.push_back(p.substr(start, i - start)); out.push_back(st.delim); start = i + st.delim.size(); }
                            i += st.delim.size(); } else ++i; }
                    if (start < p.size()) out.push_back(p.substr(start));
                } else if (st.k == Stage::Metaspace) {
                    std::string t; size_t i = 0; while (i < p.size()) { if (p[i] == ' ') { t += st.repl; ++i; } else t += p[i++]; }
                    if (st.scheme == "always" || (st.scheme == "first" && first_section)) { if (t.compare(0, st.repl.size(), st.repl) != 0) t = st.repl + t; }
                    if (!st.split) out.push_back(t);
                    else { size_t start = 0; for (size_t k = st.repl.size(); k + st.repl.size() <= t.size(); ) { if (t.compare(k, st.repl.size(), st.repl) == 0) { out.push_back(t.substr(start, k - start)); start = k; k += st.repl.size(); } else ++k; }
                           out.push_back(t.substr(start)); }
                } else out.push_back(p);  // ByteLevel: conversion happens in bpe_word
            }
            pieces.swap(out);
        }
        return pieces;
    }
    // split `s` on added tokens matching `normalized_flag`; returns (text, id or -1)
    std::vector<std::pair<std::string, int>> split_added(const std::string& s, bool normalized_flag) const {
        std::vector<std::pair<std::string, int>> out; size_t i = 0, start = 0;
        while (i < s.size()) {
            const AddedToken* best = nullptr;
            for (auto& a : added) if (a.normalized == normalized_flag && !a.content.empty() && s.compare(i, a.content.size(), a.content) == 0 && (!best || a.content.size() > best->content.size())) best = &a;
            if (best) {
                std::string before = s.substr(start, i - start);
                if (best->lstrip) {  // drop whitespace before the token (it belongs to the token)
                    size_t e = 0, k = 0; while (k < before.size()) { size_t w = ws_len_at(before, k); if (w) { k += w; } else { k += (w = 1); while (k < before.size() && ((unsigned char)before[k] & 0xC0) == 0x80) ++k; e = k; } }
                    before.resize(e);
                }
                if (!before.empty()) out.emplace_back(before, -1);
                out.emplace_back(best->content, best->id); i += best->content.size();
                if (best->rstrip) while (i < s.size()) { size_t w = ws_len_at(s, i); if (!w) break; i += w; }
                start = i; }
            else ++i;
        }
        if (start < s.size()) out.emplace_back(s.substr(start), -1);
        return out;
    }
    std::vector<int> encode(const std::string& text, bool add_special = true) const {
        std::vector<int> ids; if (add_special) ids = bos_prefix;
        bool first = true;
        for (auto& seg : split_added(text, false)) {
            if (seg.second >= 0) { ids.push_back(seg.second); first = false; continue; }
            std::string norm = normalize(seg.first);
            for (auto& seg2 : split_added(norm, true)) {
                if (seg2.second >= 0) { ids.push_back(seg2.second); first = false; continue; }
                for (auto& w : pretokenize(seg2.first, first)) for (int id : bpe_word(w)) ids.push_back(id);
                first = false;
            }
        }
        if (add_special) ids.insert(ids.end(), eos_suffix.begin(), eos_suffix.end());
        return ids;
    }

    std::string decode(const std::vector<int>& ids, bool skip_special = true) const {
        std::string out;
        if (byte_level) {
            for (int id : ids) { if (id < 0 || id >= (int)id_to_tok.size()) continue;
                if (is_special[id]) { if (!skip_special) out += id_to_tok[id]; continue; }
                Text t(id_to_tok[id]); for (size_t i = 0; i < t.n(); ++i) { auto it = u2b.find(t.cp[i]); if (it != u2b.end()) out += (char)it->second; else out += utf8(t.cp[i]); } }
            return out;
        }
        for (int id : ids) { if (id < 0 || id >= (int)id_to_tok.size()) continue;
            if (is_special[id]) { if (!skip_special) out += id_to_tok[id]; continue; }
            const std::string& tk = id_to_tok[id];
            if (tk.size() == 6 && tk[0] == '<' && tk[1] == '0' && tk[2] == 'x' && tk[5] == '>') { out += (char)strtol(tk.substr(3, 2).c_str(), nullptr, 16); continue; }
            size_t i = 0; while (i < tk.size()) { if (tk.compare(i, 3, "\xe2\x96\x81") == 0) { out += ' '; i += 3; } else out += tk[i++]; } }
        { size_t k = 0; while ((int)k < strip_start && k < out.size() && out[k] == ' ') ++k; out.erase(0, k); }
        return out;
    }
};

}  // namespace weft_tok
