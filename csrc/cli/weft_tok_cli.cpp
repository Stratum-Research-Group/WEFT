// weft_tok: tokenizer parity helper.   weft_tok encode TOKENIZER_DIR_OR_JSON < strings.jsonl  -> one JSON id array per line
//                                     weft_tok decode TOKENIZER_DIR_OR_JSON < ids.jsonl      -> one JSON string per line
//                                     weft_tok chat   TOKENIZER_DIR_OR_JSON < messages.jsonl -> rendered chat prompt per line
// Build: g++ -O2 -std=c++17 csrc/cli/weft_tok_cli.cpp -o build/weft_tok
#include <iostream>
#include "weft_chat_template.h"
using namespace weft_tok;
static std::string esc(const std::string& s) { std::string r = "\""; for (unsigned char c : s) { if (c == '"' || c == '\\') { r += '\\'; r += c; } else if (c == '\n') r += "\\n"; else if (c == '\r') r += "\\r"; else if (c == '\t') r += "\\t"; else if (c < 0x20) { char b[8]; snprintf(b, 8, "\\u%04x", c); r += b; } else r += c; } return r + "\""; }
int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage: weft_tok encode|decode|chat TOKENIZER [--no-special]\n"; return 2; }
    try {
        Tokenizer t; t.load(argv[2]); std::string mode = argv[1]; bool special = !(argc > 3 && std::string(argv[3]) == "--no-special");
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            Json j = JsonParser(line.data(), line.size()).parse();
            if (mode == "encode") { auto ids = t.encode(j.s, special); std::cout << "["; for (size_t i = 0; i < ids.size(); ++i) std::cout << (i ? "," : "") << ids[i]; std::cout << "]\n"; }
            else if (mode == "decode") { std::vector<int> ids; for (auto& x : j.a) ids.push_back((int)x.n); std::cout << esc(t.decode(ids)) << "\n"; }
            else if (mode == "chat") std::cout << esc(render_chat(t, j)) << "\n";
            else { std::cerr << "FAIL: unknown mode\n"; return 2; }
        }
    } catch (const std::exception& e) { std::cerr << "FAIL: " << e.what() << "\n"; return 1; }
    return 0;
}
