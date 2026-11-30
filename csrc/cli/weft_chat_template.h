// Chat prompt rendering without a Jinja engine. Three fixed renderers, chosen by distinctive text in the model's own
// tokenizer_config.json chat_template; anything unrecognised throws instead of guessing a format.
//   Qwen2.5 (ChatML with default system prompt), Llama 3.x (header ids, "Cutting Knowledge Date" system block, today's date),
//   Gemma 2 (<start_of_turn>, no system role, strict user/model alternation).
// Verified against transformers' apply_chat_template by tests/test_tokenizer_cpp.py and scripts/check_tokenizer_parity.py.
// Message content must be a plain string (no tool calls / multimodal parts).
#pragma once
#include <ctime>
#include "weft_tokenizer.h"

namespace weft_tok {

inline std::string trim_ws(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r' || s[a] == '\v' || s[a] == '\f')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r' || s[b - 1] == '\v' || s[b - 1] == '\f')) --b;
    return s.substr(a, b - a);
}

inline std::string chat_family(const Tokenizer& t) {
    const std::string& c = t.chat_template;
    if (c.empty()) throw std::runtime_error("no chat_template in tokenizer_config.json: use a plain prompt or prompt_ids");
    if (c.find("<|im_start|>") != std::string::npos && c.find("You are Qwen, created by Alibaba Cloud") != std::string::npos) return "qwen25";
    if (c.find("<|start_header_id|>") != std::string::npos && c.find("Cutting Knowledge Date") != std::string::npos) return "llama3";
    if (c.find("<start_of_turn>") != std::string::npos && c.find("System role not supported") != std::string::npos) return "gemma2";
    throw std::runtime_error("unsupported chat_template family (supported: Qwen2.5, Llama 3.x, Gemma 2): use a plain prompt or prompt_ids");
}

inline std::string render_chat(const Tokenizer& t, const Json& messages, bool add_generation_prompt = true) {
    if (messages.t != Json::Arr) throw std::runtime_error("messages must be an array");
    const std::string fam = chat_family(t);
    struct M { std::string role, content; };
    std::vector<M> ms;
    for (auto& m : messages.a) {
        const Json& c = m.at("content");
        if (c.t != Json::Str) throw std::runtime_error("message content must be a string");
        ms.push_back({m.at("role").s, c.s});
    }
    std::string out;
    if (fam == "qwen25") {
        size_t i = 0;
        if (ms.empty() || ms[0].role != "system") out += "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n";
        for (; i < ms.size(); ++i) out += "<|im_start|>" + ms[i].role + "\n" + ms[i].content + "<|im_end|>\n";
        if (add_generation_prompt) out += "<|im_start|>assistant\n";
    } else if (fam == "llama3") {
        char date[32]; time_t now = time(nullptr); struct tm tmv; localtime_r(&now, &tmv); strftime(date, sizeof date, "%d %b %Y", &tmv);
        out += t.bos_token;
        size_t i = 0; std::string sys;
        if (!ms.empty() && ms[0].role == "system") { sys = trim_ws(ms[0].content); i = 1; }
        out += "<|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: " + std::string(date) + "\n\n" + sys + "<|eot_id|>";
        for (; i < ms.size(); ++i) out += "<|start_header_id|>" + ms[i].role + "<|end_header_id|>\n\n" + trim_ws(ms[i].content) + "<|eot_id|>";
        if (add_generation_prompt) out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
    } else {  // gemma2
        out += t.bos_token;
        for (size_t i = 0; i < ms.size(); ++i) {
            if (ms[i].role == "system") throw std::runtime_error("System role not supported");
            const std::string expect = (i % 2 == 0) ? "user" : "assistant";
            if (ms[i].role != expect) throw std::runtime_error("Conversation roles must alternate user/assistant/user/assistant/...");
            out += "<start_of_turn>" + std::string(ms[i].role == "assistant" ? "model" : "user") + "\n" + trim_ws(ms[i].content) + "<end_of_turn>\n";
        }
        if (add_generation_prompt) out += "<start_of_turn>model\n";
    }
    return out;
}

}  // namespace weft_tok
