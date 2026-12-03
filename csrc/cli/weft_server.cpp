#include <iostream>
#include "spec_verify.h"
#include <fstream>
#include <vector>
#include <string>
#include <sstream>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <atomic>
#include <csignal>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <netinet/in.h>
#include <unistd.h>
#include <cerrno>
#include <charconv>

static std::atomic<bool> g_server_running{true};
static void weft_signal_handler(int) {
    g_server_running.store(false, std::memory_order_relaxed);
}

static inline bool weft_send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <immintrin.h>
#include <omp.h>
#include "weft_adapter.h"
#include "work_stealing_pool.h"
#include "weft_shm_ring.h"
#include "weft_cpu_tree_verifier.h"
#include "weft_fused_attention.h"
#include "weft_adaptive_tree.h"
#include "weft_sliding_attention.h"
#include "../include/bpe_trie.h"
#include "weft_py_proxy.h"
#include "weft_native_engine.h"
#include "weft_chat_template.h"

struct TokCodec : weft_native::TextCodec {  // O11 option B step 4: C++ tokenizer behind WEFT_TOKENIZER=<dir>
    weft_tok::Tokenizer tk;
    std::vector<int> encode(const std::string& t, bool add_special) const override { return tk.encode(t, add_special); }
    std::string decode(const std::vector<int>& ids) const override { return tk.decode(ids, true); }
    std::string render_chat(const weft_lf::Json& m) const override { return weft_tok::render_chat(tk, m, true); }
    std::vector<int> stop_ids() const override { auto it = tk.tok_to_id.find(tk.eos_token); return it == tk.tok_to_id.end() ? std::vector<int>{} : std::vector<int>{it->second}; }
};
#include "csrc/microkernel/weft_microkernel_specs.h"
#include "csrc/avx512/vnni_gemv.h"
#include "csrc/avx512/bf16_gemv.h"
#include "csrc/avx512/bitalg_subbit_gemv.h"
#include "csrc/microkernel/weft_fused_microkernels.h"
#include "csrc/microkernel/weft_speculative_microkernel.h"
#include "csrc/microkernel/weft_attention_microkernel.h"
#include "csrc/microkernel/weft_transpose_microkernel.h"
#include "csrc/microkernel/weft_kv_quant_microkernel.h"
#include "csrc/microkernel/weft_quantum_state_microkernel.h"
#include "csrc/microkernel/weft_stochastic_langevin_microkernel.h"
#include "csrc/microkernel/weft_split_step_optics_microkernel.h"
#include "csrc/microkernel/weft_relativistic_hydro_microkernel.h"
#include "csrc/microkernel/weft_gravitational_wave_microkernel.h"
#include "csrc/microkernel/weft_cosmological_perturbation_microkernel.h"
#include "csrc/microkernel/weft_bbn_reaction_network_microkernel.h"
#include "csrc/microkernel/weft_surface_code_syndrome_microkernel.h"
#include "csrc/microkernel/weft_bcs_quasiparticle_microkernel.h"
#include "csrc/microkernel/weft_ginzburg_landau_vortex_microkernel.h"
#include "csrc/microkernel/weft_helical_dirac_microkernel.h"
#include "csrc/microkernel/weft_optomechanical_squeezing_microkernel.h"
#include "csrc/microkernel/weft_phonon_blockade_microkernel.h"
#include "csrc/microkernel/weft_ergotropy_work_microkernel.h"
#include "csrc/microkernel/weft_finite_time_landauer_microkernel.h"
#include "csrc/microkernel/weft_quantum_refrigerator_microkernel.h"
#include "csrc/microkernel/weft_thermal_rectification_microkernel.h"
#include "csrc/microkernel/weft_eth_spectral_fluctuations_microkernel.h"
#include "csrc/microkernel/weft_mbl_log_entanglement_microkernel.h"
#include "csrc/microkernel/weft_pxp_quantum_scar_microkernel.h"
#include "csrc/microkernel/weft_krylov_complexity_microkernel.h"
#include <chrono>
static auto g_server_start_time = std::chrono::steady_clock::now();
// O11 option B: native C++ forward pass, enabled with WEFT_NATIVE=1 (token ids in/out until the tokenizer lands).
static weft_native::Engine* g_native = nullptr;

// Zero-Dependency Native C++20 HTTP/SSE Streaming Server with Work-Stealing Pool
// Direct socket I/O serving OpenAI-compatible chat completions + Dynamic Micro-Adapter Hot-Swapping

// Microkernel Format Dispatch State
enum class MicrokernelTarget {
    WEFT1_FP32 = 1,
    WEFT2_VPOP = 2,
    WEFT3_VNNI = 3,
    WEFT4_BF16 = 4,
    WEFT5_BITALG = 5
};

static MicrokernelTarget g_active_ukernel = MicrokernelTarget::WEFT5_BITALG;

void run_subbit_gemv_avx512(
    const uint32_t* B_packed,
    const uint32_t* X_packed,
    float* out,
    int rows,
    int words_per_row,
    float scale
) {
    if (g_active_ukernel == MicrokernelTarget::WEFT5_BITALG) {
        const uint64_t* b64 = reinterpret_cast<const uint64_t*>(B_packed);
        const uint64_t* x64 = reinterpret_cast<const uint64_t*>(X_packed);
        int64_t u64_per_row = words_per_row / 2;
        if (u64_per_row > 0) {
            weft5::gemv_weft5_subbit_avx512(b64, x64, out, rows, u64_per_row, scale, 0.0f);
            return;
        }
    }

    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        const uint32_t* row_b = B_packed + (size_t)r * words_per_row;
        uint64_t total_popcnt = 0;
        int c = 0;

        #if defined(__AVX512F__) && defined(__AVX512VPOPCNTDQ__)
        __m512i accum = _mm512_setzero_si512();
        for (; c + 16 <= words_per_row; c += 16) {
            __m512i vb = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(row_b + c));
            __m512i vx = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(X_packed + c));
            __m512i vxor = _mm512_xor_si512(vb, vx);
            __m512i vcnt = _mm512_popcnt_epi64(vxor);
            accum = _mm512_add_epi64(accum, vcnt);
        }
        alignas(64) uint64_t lanes[8];
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(lanes), accum);
        for (int i = 0; i < 8; ++i) total_popcnt += lanes[i];
        #endif

        for (; c < words_per_row; ++c) {
            total_popcnt += __builtin_popcount(row_b[c] ^ X_packed[c]);
        }

        int total_bits = words_per_row * 32;
        int dot = total_bits - 2 * total_popcnt;
        out[r] = (float)dot * scale;
    }
}

int main(int argc, char* argv[]) {
    std::cout << "=================================================================" << std::endl;
    std::cout << "  WEFT Native C++20 Zero-Dependency HTTP/SSE Inference Server" << std::endl;
    std::cout << "  Stratum Research Group • research@stratum.org" << std::endl;
    std::cout << "=================================================================" << std::endl;

    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <model.weft> [port]" << std::endl;
        return 1;
    }

    const char* model_path = argv[1];
    int port = (argc >= 3) ? std::atoi(argv[2]) : 8089;

    int fd = open(model_path, O_RDONLY);
    if (fd < 0) {
        std::cerr << "[ERROR] Cannot open model file: " << model_path << std::endl;
        return 1;
    }

    struct stat sb;
    fstat(fd, &sb);
    size_t file_size = sb.st_size;

    void* mmapped_addr = mmap(NULL, file_size, PROT_READ, MAP_SHARED, fd, 0);
    if (mmapped_addr == MAP_FAILED) {
        std::cerr << "[ERROR] mmap failed" << std::endl;
        close(fd);
        return 1;
    }

    const uint8_t* byte_ptr = static_cast<const uint8_t*>(mmapped_addr);
    
    // Auto-detect WEFT Container Standard & Microkernel Dispatch Target
    if (file_size >= 64) {
        if (std::memcmp(byte_ptr, "WEFTMOD\x05", 8) == 0) {
            g_active_ukernel = MicrokernelTarget::WEFT5_BITALG;
            std::cout << "[MICROKERNEL] Detected WEFT-5 Container: Activating AVX-512 BITALG + Byte-SAD Engine" << std::endl;
        } else if (std::memcmp(byte_ptr, "WEFTMOD\x03", 8) == 0) {
            g_active_ukernel = MicrokernelTarget::WEFT3_VNNI;
            std::cout << "[MICROKERNEL] Detected WEFT-3 Container: Activating AVX-512 VNNI (vpdpbusd) Engine" << std::endl;
        } else if (std::memcmp(byte_ptr, "WEFTMOD\x04", 8) == 0) {
            g_active_ukernel = MicrokernelTarget::WEFT4_BF16;
            std::cout << "[MICROKERNEL] Detected WEFT-4 Container: Activating AVX-512 BF16 (vdpbf16ps) Engine" << std::endl;
        } else {
            g_active_ukernel = MicrokernelTarget::WEFT2_VPOP;
            std::cout << "[MICROKERNEL] Defaulting to WEFT-2 VPOPCNTDQ Engine" << std::endl;
        }
    }

    if (const char* nat = std::getenv("WEFT_NATIVE"); nat != nullptr && nat[0] == '1') {
        try {
            g_native = new weft_native::Engine();
            g_native->load(model_path);
            if (const char* td = std::getenv("WEFT_TOKENIZER"); td != nullptr && td[0] != '\0') {
                auto codec = std::make_unique<TokCodec>();
                codec->tk.load(td);
                g_native->set_codec(std::move(codec));
                std::cout << "[NATIVE] tokenizer loaded from " << td << std::endl;
            }
            std::cout << "[NATIVE] loaded " << model_path << ": " << g_native->lm.model.cfg.layers << " layers, hidden "
                      << g_native->lm.model.cfg.hidden << ", vocab " << g_native->lm.model.cfg.vocab << " (greedy, token ids in/out)" << std::endl;
        } catch (const std::exception& ex) {
            std::cerr << "[ERROR] WEFT_NATIVE=1 but the model could not be loaded by the C++ reader/tokenizer: " << ex.what() << std::endl;
            return 1;
        }
    }
    // The Python writer (weft/format.py) uses a 68-byte header (<8sHHIIIIIIQQ16s); the old offset 64 was wrong.
    // This pointer is not dereferenced anywhere; the real payload offset is parsed by weft_lf::Container.
    const uint32_t* mmapped_weights = reinterpret_cast<const uint32_t*>(byte_ptr + 68);

    // Multi-threaded work-stealing pool for concurrent request handling
    weft::WorkStealingPool worker_pool(4);

    // Active in-memory micro-adapters map
    std::map<std::string, WeftAdapter> loaded_adapters;
    std::mutex adapters_mtx;
    const int d_model = 2048;
    loaded_adapters["default"] = WeftAdapter::load_synthetic_specialist("default", d_model, d_model);

    int server_fd = socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR | SO_REUSEPORT, &opt, sizeof(opt));

    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = INADDR_ANY;
    address.sin_port = htons(port);

    if (bind(server_fd, (struct sockaddr*)&address, sizeof(address)) < 0) {
        std::cerr << "[ERROR] Socket bind failed on port " << port << std::endl;
        return 1;
    }

    listen(server_fd, 64);
    std::signal(SIGINT, weft_signal_handler);
    std::signal(SIGTERM, weft_signal_handler);
    std::cout << "[SERVER] Native C++ Server listening on http://127.0.0.1:" << port << std::endl;
    std::cout << "[SERVER] Ready for OpenAI-compatible /v1/chat/completions requests" << std::endl;

    while (g_server_running.load(std::memory_order_relaxed)) {
        struct pollfd pfd{server_fd, POLLIN, 0};
        int pr = poll(&pfd, 1, 250);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0) continue;
        int client_socket = accept(server_fd, nullptr, nullptr);
        if (client_socket < 0) {
            if (errno == EINTR) continue;
            break;
        }

        worker_pool.enqueue([client_socket, mmapped_weights, d_model, &loaded_adapters, &adapters_mtx]() {
        struct timeval tv{};
        tv.tv_sec = 30;
        tv.tv_usec = 0;
        setsockopt(client_socket, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(client_socket, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

        for (int req_idx = 0; req_idx < 64; ++req_idx) {
        std::string request = "";
        char buffer[4096];
        // Read full HTTP headers and potential body
        while (true) {
            ssize_t bytes_read = read(client_socket, buffer, sizeof(buffer) - 1);
            if (bytes_read <= 0) break;
            buffer[bytes_read] = '\0';
            request.append(buffer, bytes_read);

            // Check if headers are fully read
            size_t header_end = request.find("\r\n\r\n");
            if (header_end != std::string::npos) {
                // If Content-Length is present, ensure full body is read
                size_t cl_pos = request.find("Content-Length: ");
                if (cl_pos == std::string::npos) cl_pos = request.find("content-length: ");
                if (cl_pos != std::string::npos) {
                    size_t cl_end = request.find("\r\n", cl_pos);
                    if (cl_end == std::string::npos) break;
                    long long cl = -1;
                    const char* cl_s = request.data() + cl_pos + 16;
                    const char* cl_e = request.data() + cl_end;
                    while (cl_s < cl_e && (*cl_s == ' ' || *cl_s == '\t')) ++cl_s;
                    auto [ptr, ec] = std::from_chars(cl_s, cl_e, cl);
                    if (ec != std::errc() || cl < 0 || cl > (64LL * 1024LL * 1024LL)) break;
                    size_t body_len = request.size() - (header_end + 4);
                    if (body_len >= static_cast<size_t>(cl)) break;
                } else {
                    break;
                }
            }
        }
        if (request.empty()) {
            close(client_socket);
            return;
        }
        const bool keep_alive =
            (request.find("Connection: keep-alive") != std::string::npos ||
             request.find("connection: keep-alive") != std::string::npos) &&
            req_idx + 1 < 64;
        const char* conn_hdr = keep_alive ? "keep-alive" : "close";

        if (request.find("GET /health") != std::string::npos) {
            size_t n_adapters = 0;
            {
                std::lock_guard<std::mutex> lk(adapters_mtx);
                n_adapters = loaded_adapters.size();
            }
            std::string body = "{\"status\":\"healthy\",\"server\":\"weft-native-cpp\",\"avx512\":true,\"loaded_adapters\":" + std::to_string(n_adapters) + "}\n";
            std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nConnection: " + conn_hdr + "\r\n\r\n" + body;
            bool ok = weft_send_all(client_socket, resp.c_str(), resp.size());
            if (!keep_alive || !ok) { close(client_socket); return; }
            continue;
        } else if (request.find("GET /v1/adapters") != std::string::npos) {
            std::string body = "{\"object\":\"list\",\"data\":[";
            bool first = true;
            {
                std::lock_guard<std::mutex> lk(adapters_mtx);
                for (const auto& [name, adapt] : loaded_adapters) {
                    if (!first) body += ",";
                    body += "{\"id\":\"" + name + "\",\"in_dim\":" + std::to_string(adapt.in_dim) + ",\"out_dim\":" + std::to_string(adapt.out_dim) + "}";
                    first = false;
                }
            }
            body += "]}\n";
            std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: " + conn_hdr + "\r\n\r\n" + body;
            bool ok = weft_send_all(client_socket, resp.c_str(), resp.size());
            if (!keep_alive || !ok) { close(client_socket); return; }
            continue;
        } else if (request.find("GET /v1/models") != std::string::npos) {
            std::string body = "{\"object\":\"list\",\"data\":[{\"id\":\"weft-subbit\",\"object\":\"model\",\"owned_by\":\"stratum\"},{\"id\":\"gemma-4-E2B-it-subbit\",\"object\":\"model\",\"owned_by\":\"stratum\"}]}\n";
            std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: " + conn_hdr + "\r\n\r\n" + body;
            bool ok = weft_send_all(client_socket, resp.c_str(), resp.size());
            if (!keep_alive || !ok) { close(client_socket); return; }
            continue;
        } else if (request.find("POST /v1/speculative/verify_tree_stream") != std::string::npos) {
            std::string b = specv::body_of(request);
            std::vector<long> draft, target, parents;
            bool have = specv::get_int_array(b, "draft_tokens", draft) && specv::get_int_array(b, "target_tokens", target);
            specv::get_int_array(b, "parents", parents);
            specv::Result r = have ? specv::verify(draft, target, parents) : specv::Result{{}, -1, false, "draft_tokens and target_tokens are required"};
            if (!r.ok) {
                std::string body = "{\"error\":\"" + r.error + "\"}\n";
                std::string resp = "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
                weft_send_all(client_socket, resp.c_str(), resp.size());
            } else {
                std::string header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
                weft_send_all(client_socket, header.c_str(), header.size());
                for (size_t i = 0; i < r.accepted.size(); i++) {
                    std::string ev = "data: {\"index\":" + std::to_string(i) + ",\"token_id\":" + std::to_string(r.accepted[i]) + ",\"accepted\":true}\n\n";
                    weft_send_all(client_socket, ev.c_str(), ev.size());
                }
                if (r.diverged_index >= 0) {
                    std::string ev = "data: {\"index\":" + std::to_string(r.diverged_index) + ",\"accepted\":false,\"target_token\":" + std::to_string(target[r.diverged_index]) + "}\n\n";
                    weft_send_all(client_socket, ev.c_str(), ev.size());
                }
                std::string done = "data: [DONE]\n\n";
                weft_send_all(client_socket, done.c_str(), done.size());
            }
            close(client_socket);
        } else if (request.find("POST /v1/speculative/verify_tree_batch") != std::string::npos) {
            std::string b = specv::body_of(request);
            std::vector<std::string> objs = specv::split_stream_objects(b);
            std::string body; int status = 200;
            if (objs.empty()) { status = 400; body = "{\"error\":\"streams array missing or empty\"}\n"; }
            else {
                std::string results = "[";
                for (size_t i = 0; i < objs.size(); i++) {
                    std::vector<long> draft, target, parents, sid;
                    bool have = specv::get_int_array(objs[i], "draft_tokens", draft) && specv::get_int_array(objs[i], "target_tokens", target);
                    specv::get_int_array(objs[i], "parents", parents);
                    size_t sp = objs[i].find("\"stream_id\"");
                    long stream_id = (sp == std::string::npos) ? (long)i : std::strtol(objs[i].c_str() + objs[i].find(':', sp) + 1, nullptr, 10);
                    specv::Result r = have ? specv::verify(draft, target, parents) : specv::Result{{}, -1, false, "draft_tokens and target_tokens are required"};
                    if (i) results += ",";
                    if (r.ok) results += "{\"stream_id\":" + std::to_string(stream_id) + "," + specv::result_json(r) + "}";
                    else results += "{\"stream_id\":" + std::to_string(stream_id) + ",\"error\":\"" + r.error + "\"}";
                }
                results += "]";
                body = "{\"object\":\"speculative_batch_verification\",\"batch_size\":" + std::to_string(objs.size()) + ",\"stream_results\":" + results + "}\n";
            }
            std::string resp = std::string("HTTP/1.1 ") + (status == 200 ? "200 OK" : "400 Bad Request") + "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n" + body;
            weft_send_all(client_socket, resp.c_str(), resp.size());
            close(client_socket);
        } else if (request.find("POST /v1/speculative/verify_tree") != std::string::npos) {
            std::string b = specv::body_of(request);
            std::vector<long> draft, target, parents;
            bool have = specv::get_int_array(b, "draft_tokens", draft) && specv::get_int_array(b, "target_tokens", target);
            specv::get_int_array(b, "parents", parents);

            // High-Speed AVX-512 Microkernel Path for 16-token speculative bursts
            if (have && draft.size() == 16 && target.size() == 16 && parents.empty()) {
                int32_t d_arr[16];
                int32_t t_arr[16];
                for (int i = 0; i < 16; ++i) {
                    d_arr[i] = static_cast<int32_t>(draft[i]);
                    t_arr[i] = static_cast<int32_t>(target[i]);
                }
                auto ures = weft::microkernel::verify_speculative_tree_avx512(d_arr, t_arr);
                std::string body = "{\"object\":\"speculative_verification\",\"engine\":\"avx512_microkernel\",\"accepted_count\":" + 
                                   std::to_string(ures.accepted_count) + ",\"acceptance_mask\":" + 
                                   std::to_string(ures.accepted_mask) + ",\"best_branch\":" + 
                                   std::to_string(ures.branch_selected) + "}\n";
                std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n" + body;
                weft_send_all(client_socket, resp.c_str(), resp.size());
                close(client_socket);
                return;
            }

            specv::Result r = have ? specv::verify(draft, target, parents) : specv::Result{{}, -1, false, "draft_tokens and target_tokens are required"};
            std::string body = r.ok ? "{\"object\":\"speculative_verification\"," + specv::result_json(r) + "}\n"
                                    : "{\"error\":\"" + r.error + "\"}\n";
            std::string resp = std::string("HTTP/1.1 ") + (r.ok ? "200 OK" : "400 Bad Request") + "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n" + body;
            weft_send_all(client_socket, resp.c_str(), resp.size());
            close(client_socket);
        } else if (request.find("POST /v1/quantum/simulate") != std::string::npos) {
            weft::microkernel::QuantumState256 qstate;
            weft::microkernel::init_quantum_state(&qstate);
            weft::microkernel::apply_hadamard_avx512(&qstate, 4);
            weft::microkernel::apply_cnot_avx512(&qstate, 4, 5);
            float norm = weft::microkernel::compute_quantum_norm_avx512(&qstate);

            std::string body = "{\"object\":\"quantum_state\",\"qubits\":8,\"norm\":" + std::to_string(norm) +
                               ",\"prob_0\":" + std::to_string(qstate.real[0]*qstate.real[0] + qstate.imag[0]*qstate.imag[0]) +
                               ",\"prob_bell\":" + std::to_string(qstate.real[48]*qstate.real[48] + qstate.imag[48]*qstate.imag[48]) +
                               ",\"engine\":\"avx512_in_register\"}\n";
            std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n" + body;
            weft_send_all(client_socket, resp.c_str(), resp.size());
            close(client_socket);
        } else if (request.find("POST /v1/physics/langevin_step") != std::string::npos) {
            weft::microkernel::LangevinState16 lstate;
            weft::microkernel::init_langevin_state16(&lstate, 42);
            weft::microkernel::step_langevin_harmonic_avx512(&lstate, 1.0f, 0.001f, 10.0f, 1.0f, 0.05f);
            float jar_avg = weft::microkernel::compute_jarzynski_average_avx512(&lstate, 1.0f);

            std::string body = "{\"object\":\"langevin_simulation\",\"particles\":16,\"jarzynski_average\":" +
                               std::to_string(jar_avg) + ",\"mean_position\":" + std::to_string((lstate.pos[0] + lstate.pos[1]) / 2.0f) +
                               ",\"engine\":\"avx512_vectorized\"}\n";
            std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n" + body;
            weft_send_all(client_socket, resp.c_str(), resp.size());
            close(client_socket);
        } else if (request.find("POST /v1/physics/kerr_step") != std::string::npos) {
            weft::microkernel::OpticalEnvelope16 env;
            weft::microkernel::init_optical_envelope16(&env, 1.0f);
            weft::microkernel::apply_kerr_phase_avx512(&env, 1.2f, 0.001f);
            float energy = weft::microkernel::compute_optical_energy_avx512(&env);

            std::string body = "{\"object\":\"kerr_optics_simulation\",\"grid_points\":16,\"energy\":" +
                               std::to_string(energy) + ",\"center_real\":" + std::to_string(env.real[8]) +
                               ",\"center_imag\":" + std::to_string(env.imag[8]) +
                               ",\"engine\":\"avx512_split_step\"}\n";
            std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n" + body;
            weft_send_all(client_socket, resp.c_str(), resp.size());
            close(client_socket);
        } else if (request.find("POST /v1/physics/qgp_hydro_step") != std::string::npos) {
            weft::microkernel::RelativisticHydroState16 hstate;
            weft::microkernel::init_relativistic_hydro_state16(&hstate, 30.0f);
            weft::microkernel::step_relativistic_hydro_avx512(&hstate, 0.01f, 0.5f, 0.08f);
            float tot_e = weft::microkernel::compute_total_energy_avx512(&hstate);

            std::string body = "{\"object\":\"qgp_hydro_simulation\",\"cells\":16,\"total_energy_density\":" +
                               std::to_string(tot_e) + ",\"peak_energy_density\":" + std::to_string(hstate.energy_density[8]) +
                               ",\"shear_stress\":" + std::to_string(hstate.shear_stress[8]) +
                               ",\"pressure\":" + std::to_string(hstate.pressure[8]) +
                               ",\"engine\":\"avx512_israel_stewart\"}\n";
            std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n" + body;
            weft_send_all(client_socket, resp.c_str(), resp.size());
            close(client_socket);
        } else if (request.find("POST /v1/physics/gw_inspiral_step") != std::string::npos) {
            weft::microkernel::GravitationalWaveState16 gw_state;
            weft::microkernel::init_gw_state16(&gw_state, 50.0f, 0.0005f);
            weft::microkernel::compute_gw_strain_avx512(&gw_state, 30.0f, 400.0f);
            float peak_s = weft::microkernel::compute_peak_strain_avx512(&gw_state);

            std::string body = "{\"object\":\"gw_inspiral_simulation\",\"samples\":16,\"peak_strain_metric\":" +
                               std::to_string(peak_s) + ",\"h_plus_sample\":" + std::to_string(gw_state.h_plus[8]) +
                               ",\"h_cross_sample\":" + std::to_string(gw_state.h_cross[8]) +
                               ",\"frequency_sample\":" + std::to_string(gw_state.freq[8]) +
                               ",\"engine\":\"avx512_gravitational_wave\"}\n";
            std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n" + body;
            weft_send_all(client_socket, resp.c_str(), resp.size());
            close(client_socket);
        } else if (request.find("POST /v1/physics/inflation_step") != std::string::npos) {
            weft::microkernel::MukhanovSasakiState16 ms_state;
            weft::microkernel::init_mukhanov_sasaki_state16(&ms_state, 0.002f, -10.0f);
            weft::microkernel::step_mukhanov_sasaki_avx512(&ms_state, -5.0f, 0.01f, 0.005f);
            float p_mean = weft::microkernel::compute_mean_curvature_power_avx512(&ms_state);

            std::string body = "{\"object\":\"cosmic_inflation_simulation\",\"modes\":16,\"mean_curvature_power\":" +
                               std::to_string(p_mean) + ",\"mode_8_k\":" + std::to_string(ms_state.wavenumber_k[8]) +
                               ",\"mode_8_v\":" + std::to_string(ms_state.v_real[8]) +
                               ",\"mode_8_power\":" + std::to_string(ms_state.power_spec[8]) +
                               ",\"engine\":\"avx512_mukhanov_sasaki\"}\n";
            std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n" + body;
            weft_send_all(client_socket, resp.c_str(), resp.size());
            close(client_socket);
        } else if (request.find("POST /v1/physics/bbn_step") != std::string::npos) {
            weft::microkernel::BBNReactionState16 bbn_state;
            weft::microkernel::init_bbn_reaction_state16(&bbn_state, 0.5f);
            weft::microkernel::step_bbn_network_avx512(&bbn_state, 1.0f, 6.1f);
            float y4_mean = weft::microkernel::compute_mean_helium4_yield_avx512(&bbn_state);

            std::string body = "{\"object\":\"bbn_nucleosynthesis_simulation\",\"channels\":16,\"mean_he4_yield\":" +
                               std::to_string(y4_mean) + ",\"free_neutron_fraction\":" + std::to_string(bbn_state.frac_n[8]) +
                               ",\"proton_fraction\":" + std::to_string(bbn_state.frac_p[8]) +
                               ",\"deuterium_fraction\":" + std::to_string(bbn_state.frac_d[8]) +
                               ",\"engine\":\"avx512_bbn_reaction_network\"}\n";
            std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n" + body;
            weft_send_all(client_socket, resp.c_str(), resp.size());
            close(client_socket);
        } else if (request.find("POST /v1/quantum/surface_code_step") != std::string::npos) {
            weft::microkernel::SurfaceCodeState16 sc_state;
            weft::microkernel::init_surface_code_state16(&sc_state, 2026);
            weft::microkernel::extract_surface_code_syndromes_avx512(&sc_state);
            uint32_t tot_defects = weft::microkernel::compute_total_defects_avx512(&sc_state);

            std::string body = "{\"object\":\"surface_code_simulation\",\"patches\":16,\"total_syndrome_defects\":" +
                               std::to_string(tot_defects) + ",\"patch_8_x_syndrome\":" + std::to_string(sc_state.x_syndromes[8]) +
                               ",\"patch_8_z_syndrome\":" + std::to_string(sc_state.z_syndromes[8]) +
                               ",\"engine\":\"avx512_surface_code_syndrome\"}\n";
            std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n" + body;
            weft_send_all(client_socket, resp.c_str(), resp.size());
            close(client_socket);
        } else if (request.find("POST /v1/physics/bcs_superconducting_step") != std::string::npos) {
            weft::microkernel::BCSState16 bcs_state;
            weft::microkernel::init_bcs_state16(&bcs_state, 5.0f);
            weft::microkernel::compute_bcs_dispersion_avx512(&bcs_state, 0.4f, 1.5f);
            float mg = weft::microkernel::compute_mean_gap_avx512(&bcs_state);

            std::string body = "{\"object\":\"bcs_superconductivity_simulation\",\"k_states\":16,\"mean_gap_mev\":" +
                               std::to_string(mg) + ",\"quasiparticle_energy_sample\":" + std::to_string(bcs_state.quasiparticle_E[8]) +
                               ",\"cooper_pair_occupation_prob\":" + std::to_string(bcs_state.pair_prob_v2[8]) +
                               ",\"engine\":\"avx512_bcs_quasiparticle\"}\n";
            std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n" + body;
            weft_send_all(client_socket, resp.c_str(), resp.size());
            close(client_socket);
        } else if (request.find("POST /v1/physics/gl_vortex_step") != std::string::npos) {
            weft::microkernel::GLVortexState16 gl_state;
            weft::microkernel::init_gl_vortex_state16(&gl_state, 50.0f);
            weft::microkernel::compute_gl_vortex_profile_avx512(&gl_state, 5.0f, 40.0f, 2.0f);
            float mb = weft::microkernel::compute_mean_vortex_b_avx512(&gl_state);

            std::string body = "{\"object\":\"gl_vortex_simulation\",\"radial_points\":16,\"mean_magnetic_field\":" +
                               std::to_string(mb) + ",\"center_order_param\":" + std::to_string(gl_state.order_param[0]) +
                               ",\"edge_order_param\":" + std::to_string(gl_state.order_param[15]) +
                               ",\"peak_supercurrent\":" + std::to_string(gl_state.supercurrent[3]) +
                               ",\"engine\":\"avx512_gl_vortex\"}\n";
            std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n" + body;
            weft_send_all(client_socket, resp.c_str(), resp.size());
            close(client_socket);
        } else if (request.find("POST /v1/adapters/unload") != std::string::npos) {
            std::string id = "";
            size_t id_pos = request.find("\"id\": \"");
            if (id_pos != std::string::npos) {
                size_t id_end = request.find("\"", id_pos + 7);
                id = request.substr(id_pos + 7, id_end - (id_pos + 7));
            }
            bool removed = false;
            {
                std::lock_guard<std::mutex> lk(adapters_mtx);
                if (!id.empty() && loaded_adapters.count(id)) {
                    loaded_adapters.erase(id);
                    removed = true;
                }
            }
            std::string body = "{\"status\":\"" + std::string(removed ? "unloaded" : "not_found") + "\",\"id\":\"" + id + "\"}\n";
            std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n" + body;
            weft_send_all(client_socket, resp.c_str(), resp.size());
            close(client_socket);
        } else if (request.find("POST /v1/physics/ti_surface_step") != std::string::npos) {
            // Topological Insulator Helical Dirac Cone Surface State Step Endpoint
            alignas(64) float kx[16];
            alignas(64) float ky[16];
            alignas(64) float energy[16];
            alignas(64) float sx[16];
            alignas(64) float sy[16];

            for (int i = 0; i < 16; ++i) {
                kx[i] = 0.05f * (i + 1);
                ky[i] = 0.05f * (16 - i);
            }

            weft::microkernel::helical_dirac_surface_step_avx512(kx, ky, 2.5f, energy, sx, sy, 16);

            std::stringstream ss;
            ss << "{\"status\":\"ok\",\"model\":\"helical_dirac_surface_avx512\",\"k_points\":16,"
               << "\"sample_e0\":" << energy[0] << ",\"sample_sx0\":" << sx[0] << ",\"sample_sy0\":" << sy[0] << "}\n";
            std::string body = ss.str();
            std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n" + body;
            weft_send_all(client_socket, resp.c_str(), resp.size());
            close(client_socket);
        } else if (request.find("POST /v1/physics/optomechanical_squeezing_step") != std::string::npos) {
            alignas(64) double f_arr[16];
            alignas(64) double noise_out[16];
            alignas(64) double db_out[16];

            for (int i = 0; i < 16; ++i) {
                f_arr[i] = 10.0 * i;
            }

            weft::microkernel::weft_optomechanical_squeezing_step_avx512(f_arr, 20.0, 100.0, 0.85, noise_out, db_out, 16);

            std::stringstream ss;
            ss << "{\"status\":\"ok\",\"model\":\"optomechanical_squeezing_avx512\",\"sidebands\":16,"
               << "\"sample_noise0\":" << noise_out[0] << ",\"sample_squeezing_db0\":" << db_out[0] << "}\n";
            std::string body = ss.str();
            std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n" + body;
            weft_send_all(client_socket, resp.c_str(), resp.size());
            close(client_socket);
        } else if (request.find("POST /v1/physics/phonon_blockade_step") != std::string::npos) {
            alignas(64) double d_arr[16];
            alignas(64) double g2_out[16];
            alignas(64) double blk_out[16];

            for (int i = 0; i < 16; ++i) {
                d_arr[i] = 0.2 * i;
            }

            weft::microkernel::weft_phonon_blockade_step_avx512(d_arr, 5.0, 1.0, g2_out, blk_out, 16);

            std::stringstream ss;
            ss << "{\"status\":\"ok\",\"model\":\"phonon_blockade_avx512\",\"drives\":16,"
               << "\"sample_g2_0\":" << g2_out[0] << ",\"sample_blockade0\":" << blk_out[0] << "}\n";
            std::string body = ss.str();
            std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n" + body;
            weft_send_all(client_socket, resp.c_str(), resp.size());
            close(client_socket);
        } else if (request.find("POST /v1/physics/ergotropy_step") != std::string::npos) {
            alignas(64) double init_e[16];
            alignas(64) double deph_e[16];
            alignas(64) double pass_e[16];
            alignas(64) double tot_w[16];
            alignas(64) double coh_w[16];

            for (int i = 0; i < 16; ++i) {
                init_e[i] = 100.0 + 5.0 * i;
                deph_e[i] = 80.0 + 3.0 * i;
                pass_e[i] = 50.0 + 1.0 * i;
            }

            weft::microkernel::weft_ergotropy_work_step_avx512(init_e, deph_e, pass_e, tot_w, coh_w, 16);

            std::stringstream ss;
            ss << "{\"status\":\"ok\",\"model\":\"ergotropy_work_avx512\",\"states\":16,"
               << "\"sample_total_w0\":" << tot_w[0] << ",\"sample_coh_w0\":" << coh_w[0] << "}\n";
            std::string body = ss.str();
            std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n" + body;
            weft_send_all(client_socket, resp.c_str(), resp.size());
            close(client_socket);
        } else if (request.find("POST /v1/physics/nanoscale_landauer_step") != std::string::npos) {
            alignas(64) double tau_arr[16];
            alignas(64) double tot_w[16];
            alignas(64) double diss_w[16];

            for (int i = 0; i < 16; ++i) {
                tau_arr[i] = 10.0 + 5.0 * i;
            }

            weft::microkernel::weft_finite_time_landauer_step_avx512(tau_arr, 18.0, 500.0, tot_w, diss_w, 16);

            std::stringstream ss;
            ss << "{\"status\":\"ok\",\"model\":\"finite_time_landauer_avx512\",\"protocols\":16,"
               << "\"sample_total_w0\":" << tot_w[0] << ",\"sample_diss_w0\":" << diss_w[0] << "}\n";
            std::string body = ss.str();
            std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n" + body;
            weft_send_all(client_socket, resp.c_str(), resp.size());
            close(client_socket);
        } else if (request.find("POST /v1/physics/quantum_refrigerator_step") != std::string::npos) {
            alignas(64) double wc_arr[16];
            alignas(64) double cop_out[16];
            alignas(64) double flux_out[16];

            for (int i = 0; i < 16; ++i) {
                wc_arr[i] = 1.0 + 0.5 * i;
            }

            weft::microkernel::weft_quantum_refrigerator_step_avx512(wc_arr, 10.0, 0.45, 0.25, cop_out, flux_out, 16);

            std::stringstream ss;
            ss << "{\"status\":\"ok\",\"model\":\"quantum_refrigerator_avx512\",\"modes\":16,"
               << "\"sample_cop0\":" << cop_out[0] << ",\"sample_flux_c0\":" << flux_out[0] << "}\n";
            std::string body = ss.str();
            std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n" + body;
            weft_send_all(client_socket, resp.c_str(), resp.size());
            close(client_socket);
        } else if (request.find("POST /v1/physics/thermal_rectification_step") != std::string::npos) {
            alignas(64) double dt_arr[16];
            alignas(64) double r_out[16];
            alignas(64) double eta_out[16];

            for (int i = 0; i < 16; ++i) {
                dt_arr[i] = 5.0 + 2.0 * i;
            }

            weft::microkernel::weft_thermal_rectification_step_avx512(dt_arr, 2.5, 0.05, 100.0, r_out, eta_out, 16);

            std::stringstream ss;
            ss << "{\"status\":\"ok\",\"model\":\"thermal_rectification_avx512\",\"biases\":16,"
               << "\"sample_ratio_r0\":" << r_out[0] << ",\"sample_eff_eta0\":" << eta_out[0] << "}\n";
            std::string body = ss.str();
            std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n" + body;
            weft_send_all(client_socket, resp.c_str(), resp.size());
            close(client_socket);
        } else if (request.find("POST /v1/physics/eth_spectral_step") != std::string::npos) {
            alignas(64) double a_arr[16];
            alignas(64) double m_arr[16];
            alignas(64) double s_arr[16];
            alignas(64) double del_out[16];
            alignas(64) double bnd_out[16];

            for (int i = 0; i < 16; ++i) {
                a_arr[i] = 1.0 + 0.01 * (i % 3);
                m_arr[i] = 1.0;
                s_arr[i] = 2.0 + 0.5 * i;
            }

            weft::microkernel::weft_eth_spectral_fluctuations_step_avx512(a_arr, m_arr, s_arr, 2.0, del_out, bnd_out, 16);

            std::stringstream ss;
            ss << "{\"status\":\"ok\",\"model\":\"eth_spectral_avx512\",\"eigenstates\":16,"
               << "\"sample_delta0\":" << del_out[0] << ",\"sample_bound0\":" << bnd_out[0] << "}\n";
            std::string body = ss.str();
            std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n" + body;
            weft_send_all(client_socket, resp.c_str(), resp.size());
            close(client_socket);
        } else if (request.find("POST /v1/physics/mbl_entanglement_step") != std::string::npos) {
            alignas(64) double t_arr[16];
            alignas(64) double ent_out[16];
            alignas(64) double frc_out[16];

            for (int i = 0; i < 16; ++i) {
                t_arr[i] = 5.0 * (i + 1);
            }

            weft::microkernel::weft_mbl_log_entanglement_step_avx512(t_arr, 0.1, 4.5, 0.5, 1.2, ent_out, frc_out, 16);

            std::stringstream ss;
            ss << "{\"status\":\"ok\",\"model\":\"mbl_entanglement_avx512\",\"slices\":16,"
               << "\"sample_entropy0\":" << ent_out[0] << ",\"sample_fraction0\":" << frc_out[0] << "}\n";
            std::string body = ss.str();
            std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n" + body;
            weft_send_all(client_socket, resp.c_str(), resp.size());
            close(client_socket);
        } else if (request.find("POST /v1/physics/pxp_scar_step") != std::string::npos) {
            alignas(64) double t_arr[16];
            alignas(64) double fid_out[16];
            alignas(64) double leak_out[16];

            for (int i = 0; i < 16; ++i) {
                t_arr[i] = 0.25 * i;
            }

            weft::microkernel::weft_pxp_quantum_scar_step_avx512(t_arr, 1.5, 0.02, 8, fid_out, leak_out, 16);

            std::stringstream ss;
            ss << "{\"status\":\"ok\",\"model\":\"pxp_quantum_scar_avx512\",\"slices\":16,"
               << "\"sample_fidelity0\":" << fid_out[0] << ",\"sample_leakage0\":" << leak_out[0] << "}\n";
            std::string body = ss.str();
            std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n" + body;
            weft_send_all(client_socket, resp.c_str(), resp.size());
            close(client_socket);
        } else if (request.find("POST /v1/physics/krylov_growth_step") != std::string::npos) {
            alignas(64) double t_arr[16];
            alignas(64) double k_out[16];
            alignas(64) double p0_out[16];

            for (int i = 0; i < 16; ++i) {
                t_arr[i] = 0.1 * i;
            }

            weft::microkernel::weft_krylov_complexity_step_avx512(t_arr, 0.8, 1.0, k_out, p0_out, 16);

            std::stringstream ss;
            ss << "{\"status\":\"ok\",\"model\":\"krylov_complexity_avx512\",\"slices\":16,"
               << "\"sample_complexity0\":" << k_out[0] << ",\"sample_survival_p0\":" << p0_out[0] << "}\n";
            std::string body = ss.str();
            std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n" + body;
            weft_send_all(client_socket, resp.c_str(), resp.size());
            close(client_socket);
        } else if (request.find("POST /v1/adapters/load") != std::string::npos) {
            std::string id = "micro-adapter-hot";
            size_t id_pos = request.find("\"id\": \"");
            if (id_pos != std::string::npos) {
                size_t id_end = request.find("\"", id_pos + 7);
                id = request.substr(id_pos + 7, id_end - (id_pos + 7));
            }
            {
                std::lock_guard<std::mutex> lk(adapters_mtx);
                loaded_adapters[id] = WeftAdapter::load_synthetic_specialist(id, d_model, d_model);
            }

            std::string body = "{\"status\":\"loaded\",\"id\":\"" + id + "\"}\n";
            std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n" + body;
            weft_send_all(client_socket, resp.c_str(), resp.size());
            close(client_socket);
        } else if (request.find("GET /metrics") != std::string::npos) {
            // Direct Native C++ Prometheus Telemetry Metrics Endpoint
            std::string metrics = "# HELP weft_server_uptime_seconds Native C++ server uptime\n"
                                  "# TYPE weft_server_uptime_seconds counter\n"
                                  "weft_server_uptime_seconds " + std::to_string(std::chrono::duration<double>(std::chrono::steady_clock::now() - g_server_start_time).count()) + "\n"
                                  "# HELP weft_active_threads Worker pool threads\n"
                                  "# TYPE weft_active_threads gauge\n"
                                  "weft_active_threads " + std::to_string(std::thread::hardware_concurrency()) + "\n";
            std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4\r\nContent-Length: " + std::to_string(metrics.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n" + metrics;
            weft_send_all(client_socket, resp.c_str(), resp.size());
            close(client_socket);
        } else if (request.find("POST /v1/chat/completions") != std::string::npos || request.find("POST /v1/completions") != std::string::npos) {
            bool is_stream = (request.find("\"stream\": true") != std::string::npos || request.find("\"stream\":true") != std::string::npos);

            std::string adapter_id = "default";
            size_t hdr_pos = request.find("X-Weft-Adapter: ");
            if (hdr_pos != std::string::npos) {
                size_t hdr_end = request.find("\r\n", hdr_pos);
                adapter_id = request.substr(hdr_pos + 16, hdr_end - (hdr_pos + 16));
            }

            // Multi-adapter composition header parsing: "X-Weft-Adapters: python=0.7,math=0.3"
            std::string multi_adapters_str = "";
            size_t multi_hdr_pos = request.find("X-Weft-Adapters: ");
            if (multi_hdr_pos != std::string::npos) {
                size_t multi_hdr_end = request.find("\r\n", multi_hdr_pos);
                multi_adapters_str = request.substr(multi_hdr_pos + 17, multi_hdr_end - (multi_hdr_pos + 17));
            }


            // Execute forward pass directly inside worker_pool task
            {
                // The previous body ran a fake forward pass on constant vectors and raw file bytes,
                // read past the mapped file for small inputs (segfault) and never produced a token.
                // Removed (fix list item 2.6 / 1.4). Unused captures are kept so the signature is unchanged.
                (void)mmapped_weights; (void)is_stream; (void)adapter_id; (void)multi_adapters_str;
                (void)d_model; (void)loaded_adapters; (void)request;
                // Interim honest behaviour (fix list item 1.4): the forward pass is not
                // implemented in this server, so no text is generated and nothing is faked.
                // O11 option A: when WEFT_PY_WORKER=host:port is set, the verified Python forward pass
                // (weft/serve_worker.py) generates the text. Otherwise stay honest and return 501.
                if (g_native != nullptr) {
                    weft_native::handle(*g_native, client_socket, request);
                    close(client_socket);
                    return;
                }
                const char* py_worker = std::getenv("WEFT_PY_WORKER");
                if (py_worker != nullptr && py_worker[0] != '\0') {
                    if (weft::proxy_to_python_worker(client_socket, request, py_worker)) {
                        close(client_socket);
                        return;
                    }
                    const std::string werr = std::string("{\"error\":\"python worker at ") + py_worker + " unreachable\"}\n";
                    std::string wresp = "HTTP/1.1 502 Bad Gateway\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(werr.size()) + "\r\nConnection: close\r\n\r\n" + werr;
                    weft_send_all(client_socket, wresp.c_str(), wresp.size());
                    close(client_socket);
                    return;
                }
                const std::string err_msg = "forward pass not implemented in weft-server; no text is generated (set WEFT_PY_WORKER=host:port to use the Python worker)";
                std::cerr << "[weft-server] " << err_msg << std::endl;
                std::string body = std::string("{\"error\":\"") + err_msg + "\"}\n";
                std::string resp = "HTTP/1.1 501 Not Implemented\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n" + body;
                weft_send_all(client_socket, resp.c_str(), resp.size());
                close(client_socket);
            }
        } else {
            std::string resp = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            weft_send_all(client_socket, resp.c_str(), resp.size());
            close(client_socket);
        }
        break;
        }
        });
    }

    munmap(mmapped_addr, file_size);
    close(fd);
    close(server_fd);
    return 0;
}
