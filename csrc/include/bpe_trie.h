#pragma once

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace weft {

struct BPENode {
    int token_id = -1;
    std::unordered_map<char, std::unique_ptr<BPENode>> children;
};

class BPETrieTokenizer {
private:
    std::unique_ptr<BPENode> root;
    std::unordered_map<int, std::string> id_to_token;
    std::unordered_map<std::string, int> token_to_id;
    std::unordered_map<std::string, int> merge_ranks;
    bool use_bpe_merges = false;
    bool use_byte_level = false;

public:
    BPETrieTokenizer() : root(std::make_unique<BPENode>()) {
        initialize_standard_vocab();
    }

    static BPETrieTokenizer from_json_strict(const std::string& json_path) {
        BPETrieTokenizer tok(false);
        if (!tok.load_tokenizer_json(json_path)) {
            throw std::runtime_error("Failed to load strict tokenizer.json from: " + json_path);
        }
        return tok;
    }

    bool load_tokenizer_json(const std::string& json_path) {
        std::ifstream ifs(json_path, std::ios::binary);
        if (!ifs) return false;
        std::ostringstream ss;
        ss << ifs.rdbuf();
        std::string raw = ss.str();
        if (raw.empty()) return false;
        return load_tokenizer_json_str(raw);
    }

    bool load_tokenizer_json_str(const std::string& raw) {
        root = std::make_unique<BPENode>();
        id_to_token.clear();
        token_to_id.clear();
        merge_ranks.clear();
        use_bpe_merges = false;
        use_byte_level = (raw.find("\"ByteLevel\"") != std::string::npos);

        size_t p = 0;
        if (!parse_root_object(raw, p)) {
            id_to_token.clear();
            token_to_id.clear();
            merge_ranks.clear();
            return false;
        }
        if (token_to_id.empty()) return false;
        use_bpe_merges = true;
        return true;
    }

    void add_token(int id, const std::string& token) {
        id_to_token[id] = token;
        token_to_id[token] = id;
        BPENode* curr = root.get();
        for (char c : token) {
            if (curr->children.find(c) == curr->children.end()) {
                curr->children[c] = std::make_unique<BPENode>();
            }
            curr = curr->children[c].get();
        }
        curr->token_id = id;
    }

    size_t vocab_size() const { return id_to_token.size(); }

    std::vector<int> encode(const std::string& text) const {
        if (use_bpe_merges) {
            return encode_bpe(text);
        }
        std::vector<int> tokens;
        size_t i = 0;
        while (i < text.size()) {
            const BPENode* curr = root.get();
            int longest_match_id = -1;
            size_t match_len = 0;
            for (size_t j = i; j < text.size(); ++j) {
                char c = text[j];
                auto it = curr->children.find(c);
                if (it == curr->children.end()) break;
                curr = it->second.get();
                if (curr->token_id != -1) {
                    longest_match_id = curr->token_id;
                    match_len = j - i + 1;
                }
            }
            if (longest_match_id != -1) {
                tokens.push_back(longest_match_id);
                i += match_len;
            } else {
                tokens.push_back(static_cast<uint8_t>(text[i]));
                i += 1;
            }
        }
        return tokens;
    }

    std::string decode(int token_id) const {
        auto it = id_to_token.find(token_id);
        if (it != id_to_token.end()) {
            return use_byte_level ? byte_level_to_bytes(it->second) : it->second;
        }
        if (!use_bpe_merges && token_id >= 0 && token_id < 256) {
            return std::string(1, static_cast<char>(token_id));
        }
        return "";
    }

    std::string decode(const std::vector<int>& tokens) const {
        std::string res;
        for (int id : tokens) {
            res += decode(id);
        }
        return res;
    }

private:
    explicit BPETrieTokenizer(bool init_defaults) : root(std::make_unique<BPENode>()) {
        if (init_defaults) initialize_standard_vocab();
    }

    // Minimal clean defaults only (canned prompt/answer tokens removed per FIX 5 / G2).
    void initialize_standard_vocab() {
        for (int b = 0; b < 256; ++b) {
            id_to_token[b] = std::string(1, static_cast<char>(b));
        }
    }

    static std::string utf8_cp(uint32_t cp) {
        std::string r;
        if (cp < 0x80) r += static_cast<char>(cp);
        else if (cp < 0x800) {
            r += static_cast<char>(0xC0 | (cp >> 6));
            r += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            r += static_cast<char>(0xE0 | (cp >> 12));
            r += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            r += static_cast<char>(0x80 | (cp & 0x3F));
        }
        return r;
    }

    static const std::vector<std::string>& byte_to_unicode_table() {
        static const std::vector<std::string> tbl = []() {
            std::vector<std::string> out(256);
            std::vector<bool> keep(256, false);
            for (int b = 33; b <= 126; ++b) keep[b] = true;
            for (int b = 161; b <= 172; ++b) keep[b] = true;
            for (int b = 174; b <= 255; ++b) keep[b] = true;
            int n = 0;
            for (int b = 0; b < 256; ++b) {
                uint32_t cp = keep[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + n++);
                out[b] = utf8_cp(cp);
            }
            return out;
        }();
        return tbl;
    }

    static std::string bytes_to_byte_level(const std::string& raw) {
        const auto& tbl = byte_to_unicode_table();
        std::string out;
        for (unsigned char c : raw) out += tbl[c];
        return out;
    }

    static std::string byte_level_to_bytes(const std::string& tok) {
        static const std::unordered_map<std::string, unsigned char> rev = []() {
            std::unordered_map<std::string, unsigned char> m;
            const auto& tbl = byte_to_unicode_table();
            for (int b = 0; b < 256; ++b) m[tbl[b]] = static_cast<unsigned char>(b);
            return m;
        }();
        std::string out;
        size_t i = 0;
        while (i < tok.size()) {
            unsigned char c = static_cast<unsigned char>(tok[i]);
            size_t len = (c < 0x80) ? 1 : ((c >> 5) == 6 ? 2 : ((c >> 4) == 14 ? 3 : 4));
            if (i + len > tok.size()) len = 1;
            std::string ch = tok.substr(i, len);
            auto it = rev.find(ch);
            if (it != rev.end()) out += static_cast<char>(it->second);
            else out += ch;
            i += len;
        }
        return out;
    }

    std::vector<std::string> split_utf8(const std::string& s) const {
        std::vector<std::string> sym;
        size_t i = 0;
        while (i < s.size()) {
            unsigned char c = static_cast<unsigned char>(s[i]);
            size_t len = (c < 0x80) ? 1 : ((c >> 5) == 6 ? 2 : ((c >> 4) == 14 ? 3 : 4));
            if (i + len > s.size()) len = 1;
            sym.push_back(s.substr(i, len));
            i += len;
        }
        return sym;
    }

    std::vector<int> encode_bpe(const std::string& text) const {
        std::string work = use_byte_level ? bytes_to_byte_level(text) : text;
        std::vector<std::string> word = split_utf8(work);
        if (word.empty()) return {};

        while (word.size() > 1) {
            int best_rank = std::numeric_limits<int>::max();
            size_t best_idx = std::string::npos;
            for (size_t i = 0; i + 1 < word.size(); ++i) {
                auto it = merge_ranks.find(word[i] + '\x00' + word[i + 1]);
                if (it != merge_ranks.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = i;
                }
            }
            if (best_idx == std::string::npos) break;
            std::vector<std::string> next;
            next.reserve(word.size() - 1);
            for (size_t i = 0; i < word.size(); ++i) {
                if (i == best_idx) {
                    next.push_back(word[i] + word[i + 1]);
                    ++i;
                } else {
                    next.push_back(word[i]);
                }
            }
            word.swap(next);
        }

        std::vector<int> ids;
        for (const auto& s : word) {
            auto it = token_to_id.find(s);
            if (it != token_to_id.end()) {
                ids.push_back(it->second);
            }
        }
        return ids;
    }

    // Minimal recursive JSON parser for HF tokenizer.json ("model.vocab", "model.merges", "added_tokens")
    static void skip_ws(const std::string& s, size_t& p) {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t')) ++p;
    }

    static bool parse_str(const std::string& s, size_t& p, std::string& out) {
        skip_ws(s, p);
        if (p >= s.size() || s[p] != '"') return false;
        ++p;
        out.clear();
        while (p < s.size() && s[p] != '"') {
            if (s[p] == '\\') {
                ++p;
                if (p >= s.size()) return false;
                char esc = s[p++];
                if (esc == 'n') out += '\n';
                else if (esc == 'r') out += '\r';
                else if (esc == 't') out += '\t';
                else if (esc == 'u' && p + 4 <= s.size()) {
                    uint32_t cp = static_cast<uint32_t>(std::stoul(s.substr(p, 4), nullptr, 16));
                    p += 4;
                    out += utf8_cp(cp);
                } else {
                    out += esc;
                }
            } else {
                out += s[p++];
            }
        }
        if (p >= s.size()) return false;
        ++p;
        return true;
    }

    static bool parse_int(const std::string& s, size_t& p, int& val) {
        skip_ws(s, p);
        size_t start = p;
        if (p < s.size() && (s[p] == '-' || s[p] == '+')) ++p;
        while (p < s.size() && std::isdigit(static_cast<unsigned char>(s[p]))) ++p;
        if (p == start) return false;
        val = std::stoi(s.substr(start, p - start));
        return true;
    }

    static bool skip_val(const std::string& s, size_t& p) {
        skip_ws(s, p);
        if (p >= s.size()) return false;
        char c = s[p];
        if (c == '"') { std::string tmp; return parse_str(s, p, tmp); }
        if (c == '{') {
            ++p;
            while (true) {
                skip_ws(s, p);
                if (p < s.size() && s[p] == '}') { ++p; return true; }
                std::string k;
                if (!parse_str(s, p, k)) return false;
                skip_ws(s, p);
                if (p >= s.size() || s[p] != ':') return false;
                ++p;
                if (!skip_val(s, p)) return false;
                skip_ws(s, p);
                if (p < s.size() && s[p] == ',') { ++p; continue; }
                if (p < s.size() && s[p] == '}') { ++p; return true; }
                return false;
            }
        }
        if (c == '[') {
            ++p;
            while (true) {
                skip_ws(s, p);
                if (p < s.size() && s[p] == ']') { ++p; return true; }
                if (!skip_val(s, p)) return false;
                skip_ws(s, p);
                if (p < s.size() && s[p] == ',') { ++p; continue; }
                if (p < s.size() && s[p] == ']') { ++p; return true; }
                return false;
            }
        }
        if (s.compare(p, 4, "true") == 0) { p += 4; return true; }
        if (s.compare(p, 5, "false") == 0) { p += 5; return true; }
        if (s.compare(p, 4, "null") == 0) { p += 4; return true; }
        size_t st = p;
        while (p < s.size() && (std::isdigit(static_cast<unsigned char>(s[p])) || s[p] == '-' || s[p] == '+' || s[p] == '.' || s[p] == 'e' || s[p] == 'E')) ++p;
        return p > st;
    }

    bool parse_vocab_obj(const std::string& s, size_t& p) {
        skip_ws(s, p);
        if (p >= s.size() || s[p] != '{') return false;
        ++p;
        while (true) {
            skip_ws(s, p);
            if (p < s.size() && s[p] == '}') { ++p; return true; }
            std::string tok;
            int id = -1;
            if (!parse_str(s, p, tok)) return false;
            skip_ws(s, p);
            if (p >= s.size() || s[p] != ':') return false;
            ++p;
            if (!parse_int(s, p, id)) return false;
            add_token(id, tok);
            skip_ws(s, p);
            if (p < s.size() && s[p] == ',') { ++p; continue; }
            if (p < s.size() && s[p] == '}') { ++p; return true; }
            return false;
        }
    }

    bool parse_merges_arr(const std::string& s, size_t& p) {
        skip_ws(s, p);
        if (p >= s.size() || s[p] != '[') return false;
        ++p;
        int rank = 0;
        while (true) {
            skip_ws(s, p);
            if (p < s.size() && s[p] == ']') { ++p; return true; }
            if (s[p] == '"') {
                std::string m;
                if (!parse_str(s, p, m)) return false;
                size_t sp = m.find(' ');
                if (sp != std::string::npos) {
                    merge_ranks[m.substr(0, sp) + '\x00' + m.substr(sp + 1)] = rank++;
                }
            } else if (s[p] == '[') {
                ++p;
                std::string a, b;
                if (!parse_str(s, p, a)) return false;
                skip_ws(s, p); if (p < s.size() && s[p] == ',') ++p;
                if (!parse_str(s, p, b)) return false;
                skip_ws(s, p);
                if (p >= s.size() || s[p] != ']') return false;
                ++p;
                merge_ranks[a + '\x00' + b] = rank++;
            } else {
                return false;
            }
            skip_ws(s, p);
            if (p < s.size() && s[p] == ',') { ++p; continue; }
            if (p < s.size() && s[p] == ']') { ++p; return true; }
            return false;
        }
    }

    bool parse_model_obj(const std::string& s, size_t& p) {
        skip_ws(s, p);
        if (p >= s.size() || s[p] != '{') return false;
        ++p;
        while (true) {
            skip_ws(s, p);
            if (p < s.size() && s[p] == '}') { ++p; return true; }
            std::string k;
            if (!parse_str(s, p, k)) return false;
            skip_ws(s, p);
            if (p >= s.size() || s[p] != ':') return false;
            ++p;
            if (k == "vocab") {
                if (!parse_vocab_obj(s, p)) return false;
            } else if (k == "merges") {
                if (!parse_merges_arr(s, p)) return false;
            } else {
                if (!skip_val(s, p)) return false;
            }
            skip_ws(s, p);
            if (p < s.size() && s[p] == ',') { ++p; continue; }
            if (p < s.size() && s[p] == '}') { ++p; return true; }
            return false;
        }
    }

    bool parse_root_object(const std::string& s, size_t& p) {
        skip_ws(s, p);
        if (p >= s.size() || s[p] != '{') return false;
        ++p;
        while (true) {
            skip_ws(s, p);
            if (p < s.size() && s[p] == '}') { ++p; return true; }
            std::string k;
            if (!parse_str(s, p, k)) return false;
            skip_ws(s, p);
            if (p >= s.size() || s[p] != ':') return false;
            ++p;
            if (k == "model") {
                if (!parse_model_obj(s, p)) return false;
            } else {
                if (!skip_val(s, p)) return false;
            }
            skip_ws(s, p);
            if (p < s.size() && s[p] == ',') { ++p; continue; }
            if (p < s.size() && s[p] == '}') { ++p; return true; }
            return false;
        }
    }
};

} // namespace weft
