#pragma once

#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cctype>
#include <string>
#include <vector>
#include <unordered_map>
#include <fstream>
#include <stdexcept>
#include <iostream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

namespace weft {

struct BinaryTensorView {
    std::string name;
    int64_t rows = 0;
    int64_t cols = 0;
    int64_t data_offset = 0;
    int64_t size_bytes = 0;
    const uint8_t* ptr = nullptr;
};

class WeftMmapModel {
private:
    int fd_ = -1;
    size_t file_size_ = 0;
    const uint8_t* mapped_data_ = nullptr;
    std::unordered_map<std::string, BinaryTensorView> tensors_;
    std::string metadata_json_;
    uint32_t num_layers_ = 0;
    uint32_t hidden_size_ = 0;
    uint32_t vocab_size_ = 0;
    bool is_weft_container_ = false;

public:
    WeftMmapModel() = default;

    ~WeftMmapModel() {
        close();
    }

    /** Gate G1 strict container opener: rejects non-WEFT magic, corrupt JSON, or truncated payloads. */
    bool open_strict(const std::string& path) {
        if (!open(path)) return false;
        return is_weft_container_;
    }

    const std::string& metadata_json() const { return metadata_json_; }
    uint32_t num_layers() const { return num_layers_; }
    uint32_t hidden_size() const { return hidden_size_; }
    uint32_t vocab_size() const { return vocab_size_; }

    bool open(const std::string& path) {
        close();

        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            std::cerr << "[WeftMmapModel] Error opening file: " << path << std::endl;
            return false;
        }

        struct stat sb;
        if (fstat(fd_, &sb) == -1) {
            ::close(fd_);
            fd_ = -1;
            return false;
        }
        file_size_ = static_cast<size_t>(sb.st_size);

        mapped_data_ = static_cast<const uint8_t*>(
            mmap(nullptr, file_size_, PROT_READ, MAP_SHARED, fd_, 0)
        );

        if (mapped_data_ == MAP_FAILED) {
            std::cerr << "[WeftMmapModel] mmap failed for: " << path << std::endl;
            ::close(fd_);
            fd_ = -1;
            mapped_data_ = nullptr;
            return false;
        }

        #if defined(MADV_WILLNEED)
        madvise(const_cast<uint8_t*>(mapped_data_), file_size_, MADV_WILLNEED);
        #endif

        return parse_header();
    }

    void close() {
        if (mapped_data_ && mapped_data_ != MAP_FAILED) {
            munmap(const_cast<uint8_t*>(mapped_data_), file_size_);
            mapped_data_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        file_size_ = 0;
        tensors_.clear();
        metadata_json_.clear();
        num_layers_ = 0;
        hidden_size_ = 0;
        vocab_size_ = 0;
        is_weft_container_ = false;
    }

    bool has_tensor(const std::string& name) const {
        return tensors_.find(name) != tensors_.end();
    }

    const BinaryTensorView& get_tensor(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) {
            throw std::runtime_error("Tensor not found in mmap model: " + name);
        }
        return it->second;
    }

    size_t tensor_count() const {
        return tensors_.size();
    }

    size_t get_file_size() const {
        return file_size_;
    }

private:
    bool parse_header() {
        if (file_size_ < 16) {
            return false;
        }

        // Support GGUF magic "GGUF" or WEFT magic "WEFT"
        uint32_t magic = *reinterpret_cast<const uint32_t*>(mapped_data_);
        bool is_gguf = (magic == 0x46554747); // 'G' 'G' 'U' 'F'
        bool is_weft = (magic == 0x54464557); // 'W' 'E' 'F' 'T'

        if (!is_gguf && !is_weft) {
            // Raw container or PyTorch serialized checkpoint; provide whole-buffer single tensor view
            BinaryTensorView raw_view;
            raw_view.name = "raw_payload";
            raw_view.data_offset = 0;
            raw_view.size_bytes = file_size_;
            raw_view.ptr = mapped_data_;
            tensors_["raw_payload"] = raw_view;
            return true;
        }

        if (is_gguf) {
            // GGUF parsing is not implemented here; expose the header view only.
            BinaryTensorView header_view;
            header_view.name = "model_header";
            header_view.data_offset = 0;
            header_view.size_bytes = 16;
            header_view.ptr = mapped_data_;
            tensors_["model_header"] = header_view;
            return true;
        }

        // WEFT container (magic "WEFTMOD\x01"): parse the real tensor table.
        return parse_weft_container();
    }

    // Minimal cursor for the flat JSON the container writer emits
    // (objects, arrays, strings, numbers, booleans, null - no escapes beyond \" and \\).
    struct JsonCur {
        const char* p;
        const char* end;
        void ws() { while (p < end && (*p==' '||*p=='\n'||*p=='\t'||*p=='\r')) ++p; }
        bool peek(char c) { ws(); return p < end && *p == c; }
        bool eat(char c) { ws(); if (p < end && *p == c) { ++p; return true; } return false; }
        bool parse_string(std::string& out) {
            ws(); if (p >= end || *p != '"') return false; ++p; out.clear();
            while (p < end && *p != '"') {
                if (*p == '\\' && p + 1 < end) { ++p; }
                out += *p++;
            }
            if (p >= end) return false; ++p; return true;
        }
        bool parse_number(double& out) {
            ws(); const char* s = p;
            while (p < end && (isdigit(*p) || *p=='-'||*p=='+'||*p=='.'||*p=='e'||*p=='E')) ++p;
            if (p == s) return false;
            out = strtod(s, nullptr); return true;
        }
        bool skip_value() {
            ws(); if (p >= end) return false;
            if (*p == '{') {
                ++p;
                while (!peek('}')) {
                    std::string k; if (!parse_string(k)) return false;
                    if (!eat(':')) return false;
                    if (!skip_value()) return false;
                    if (!eat(',')) break;
                }
                return eat('}');
            }
            if (*p == '[') {
                ++p;
                while (!peek(']')) {
                    if (!skip_value()) return false;
                    if (!eat(',')) break;
                }
                return eat(']');
            }
            if (*p == '"') { std::string s; return parse_string(s); }
            if (*p == 't') { if (end - p >= 4 && strncmp(p, "true", 4) == 0) { p += 4; return true; } return false; }
            if (*p == 'f') { if (end - p >= 5 && strncmp(p, "false", 5) == 0) { p += 5; return true; } return false; }
            if (*p == 'n') { if (end - p >= 4 && strncmp(p, "null", 4) == 0) { p += 4; return true; } return false; }
            double d; return parse_number(d);
        }
    };

    // Read "key": <value> members of one flat object entry and record tensor views.
    bool parse_weft_container() {
        if (file_size_ < 68) return false;  // HEADER_STRUCT <8sHHIIIIIIQQ16s> is 68 bytes
        const uint8_t* h = mapped_data_;
        if (memcmp(h, "WEFTMOD\x01", 8) != 0) return false;
        auto rd32 = [&](size_t off) { uint32_t v; memcpy(&v, h + off, 4); return v; };
        uint32_t header_len = rd32(12);
        uint32_t meta_len   = rd32(16);
        num_layers_         = rd32(20);
        hidden_size_        = rd32(24);
        vocab_size_         = rd32(28);
        size_t table_len_pos = 68 + (size_t)meta_len;
        if (table_len_pos + 4 > file_size_) return false;
        metadata_json_.assign(reinterpret_cast<const char*>(h + 68), meta_len);
        uint32_t table_len = rd32(table_len_pos);
        size_t table_pos = table_len_pos + 4;
        if (table_pos + table_len > file_size_) return false;
        size_t payload_start = header_len;  // writer: header_len = 68 + meta_len + 4 + table_len
        if (payload_start > file_size_) return false;
        is_weft_container_ = true;

        JsonCur cur{reinterpret_cast<const char*>(h + table_pos),
                    reinterpret_cast<const char*>(h + table_pos + table_len)};
        if (!cur.eat('[')) return false;
        while (!cur.peek(']')) {
            if (!cur.eat('{')) return false;
            std::string name, kind;
            bool has_kind = false;
            int64_t offset = -1, length = -1, shape0 = 0, shape1 = 0;
            int shape_dims = 0;
            while (!cur.peek('}')) {
                std::string key;
                if (!cur.parse_string(key) || !cur.eat(':')) return false;
                if (key == "name") {
                    if (!cur.parse_string(name)) return false;
                } else if (key == "kind") {
                    if (!cur.parse_string(kind)) return false;
                    has_kind = true;
                } else if (key == "offset" || key == "length") {
                    double d; if (!cur.parse_number(d)) return false;
                    if (key == "offset") offset = (int64_t)d; else length = (int64_t)d;
                } else if (key == "shape") {
                    if (!cur.eat('[')) return false;
                    while (!cur.peek(']')) {
                        double d; if (!cur.parse_number(d)) return false;
                        if (shape_dims == 0) shape0 = (int64_t)d; else if (shape_dims == 1) shape1 = (int64_t)d;
                        ++shape_dims;
                        if (!cur.eat(',')) break;
                    }
                    if (!cur.eat(']')) return false;
                } else if (key == "paths") {
                    // subbit entry: each path holds u_packed/v_packed/scale_h/scale_l/scale_g buffers
                    if (!cur.eat('[')) return false;
                    int pi = 0;
                    while (!cur.peek(']')) {
                        if (!cur.eat('{')) return false;
                        while (!cur.peek('}')) {
                            std::string bufkey;
                            if (!cur.parse_string(bufkey) || !cur.eat(':')) return false;
                            if (!cur.eat('{')) { if (!cur.skip_value()) return false; }
                            else {
                                int64_t boff = -1, blen = -1; int64_t bs0 = 0, bs1 = 0; int bdims = 0;
                                while (!cur.peek('}')) {
                                    std::string fk;
                                    if (!cur.parse_string(fk) || !cur.eat(':')) return false;
                                    if (fk == "offset") { double d; if(!cur.parse_number(d)) return false; boff=(int64_t)d; }
                                    else if (fk == "length") { double d; if(!cur.parse_number(d)) return false; blen=(int64_t)d; }
                                    else if (fk == "shape") {
                                        if (!cur.eat('[')) return false;
                                        while (!cur.peek(']')) {
                                            double d; if (!cur.parse_number(d)) return false;
                                            if (bdims == 0) bs0=(int64_t)d; else if (bdims == 1) bs1=(int64_t)d;
                                            ++bdims; if (!cur.eat(',')) break;
                                        }
                                        if (!cur.eat(']')) return false;
                                    }
                                    else { if (!cur.skip_value()) return false; }
                                    if (!cur.eat(',')) break;
                                }
                                if (!cur.eat('}')) return false;
                                if (boff < 0 || blen < 0 || payload_start + (size_t)boff + (size_t)blen > file_size_) {
                                    return false;  // Gate G1/G6: reject truncated payload
                                }
                                {
                                    BinaryTensorView v;
                                    v.name = name + ".path" + std::to_string(pi) + "." + bufkey;
                                    v.data_offset = (int64_t)payload_start + boff;
                                    v.size_bytes = blen;
                                    v.rows = bs0; v.cols = bs1;
                                    v.ptr = mapped_data_ + payload_start + boff;
                                    tensors_[v.name] = v;
                                }
                            }
                            if (!cur.eat(',')) break;
                        }
                        if (!cur.eat('}')) return false;  // close the path object
                        ++pi;
                        if (!cur.eat(',')) break;
                    }
                    if (!cur.eat(']')) return false;
                } else if (key == "bias_info") {
                    if (!cur.eat('{')) { if (!cur.skip_value()) return false; }
                    else {
                        int64_t boff = -1, blen = -1;
                        while (!cur.peek('}')) {
                            std::string fk;
                            if (!cur.parse_string(fk) || !cur.eat(':')) return false;
                            if (fk == "offset") { double d; if(!cur.parse_number(d)) return false; boff=(int64_t)d; }
                            else if (fk == "length") { double d; if(!cur.parse_number(d)) return false; blen=(int64_t)d; }
                            else { if (!cur.skip_value()) return false; }
                            if (!cur.eat(',')) break;
                        }
                        if (!cur.eat('}')) return false;
                        if (boff < 0 || blen < 0 || payload_start + (size_t)boff + (size_t)blen > file_size_) {
                            return false;
                        }
                        {
                            BinaryTensorView v;
                            v.name = name + ".bias";
                            v.data_offset = (int64_t)payload_start + boff;
                            v.size_bytes = blen;
                            v.rows = 0; v.cols = 0;
                            v.ptr = mapped_data_ + payload_start + boff;
                            tensors_[v.name] = v;
                        }
                    }
                } else {
                    if (!cur.skip_value()) return false;
                }
                if (!cur.eat(',')) break;
            }
            if (!cur.eat('}')) return false;
            // Dense entry: single flat buffer named directly.
            if (has_kind && kind == "dense" && !name.empty()) {
                if (offset < 0 || length < 0 || payload_start + (size_t)offset + (size_t)length > file_size_) {
                    return false;
                }
                BinaryTensorView v;
                v.name = name;
                v.data_offset = (int64_t)payload_start + offset;
                v.size_bytes = length;
                v.rows = shape0; v.cols = shape1;
                v.ptr = mapped_data_ + payload_start + offset;
                tensors_[v.name] = v;
            }
            if (!cur.eat(',')) break;
        }
        if (!cur.eat(']')) return false;

        BinaryTensorView header_view;
        header_view.name = "model_header";
        header_view.data_offset = 0;
        header_view.size_bytes = 68;
        header_view.ptr = mapped_data_;
        tensors_["model_header"] = header_view;
        return true;
    }
};

} // namespace weft
