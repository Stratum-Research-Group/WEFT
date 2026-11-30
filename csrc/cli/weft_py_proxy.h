// O11 option A: forward an already-read HTTP request to the Python worker (weft/serve_worker.py)
// and relay its response bytes. No forward pass happens in C++.
#pragma once
#include <string>
#include <cstdlib>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>

namespace weft {

// hostport like "127.0.0.1:8092". Returns false if the worker is unreachable (nothing sent to client).
inline bool proxy_to_python_worker(int client_socket, const std::string& request, const std::string& hostport) {
    size_t colon = hostport.rfind(':');
    if (colon == std::string::npos) return false;
    std::string host = hostport.substr(0, colon);
    int port = std::atoi(hostport.c_str() + colon + 1);
    if (host == "localhost") host = "127.0.0.1";
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return false;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1 ||
        connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        close(fd);
        return false;
    }
    size_t off = 0;
    while (off < request.size()) {
        ssize_t n = send(fd, request.data() + off, request.size() - off, 0);
        if (n <= 0) { close(fd); return false; }
        off += static_cast<size_t>(n);
    }
    char buf[8192];
    bool any = false;
    while (true) {
        ssize_t n = read(fd, buf, sizeof(buf));
        if (n <= 0) break;
        any = true;
        size_t w = 0;
        while (w < static_cast<size_t>(n)) {
            ssize_t m = send(client_socket, buf + w, static_cast<size_t>(n) - w, 0);
            if (m <= 0) { close(fd); return true; }
            w += static_cast<size_t>(m);
        }
    }
    close(fd);
    return any;
}

}  // namespace weft
