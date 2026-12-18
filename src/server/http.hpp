// Minimal HTTP/1.1 server pieces (design §2 "HTTP core"; std + POSIX sockets, no deps).
//
//   RequestParser  incremental request parser: request line + headers (lower-cased names,
//                  64 KB head cap -> 431), bodies by Content-Length or chunked transfer coding
//                  (body cap -> 413; extensions ignored, trailers read and dropped),
//                  Expect: 100-continue detection, keep-alive rules (1.1 default on, 1.0 off).
//                  Stops at the end of one request, so pipelined bytes stay in the buffer
//                  (they are served in order; pipelining is not otherwise optimized).
//                  Rejected: obs-fold, Content-Length + Transfer-Encoding together (smuggling),
//                  non-chunked transfer codings (501), HTTP versions other than 1.0 / 1.1 (505).
//   Conn           one accepted socket: read_request with a read timeout for an incomplete
//                  request (30 s) and an idle timeout between keep-alive requests, blocking
//                  writes (SO_NOSIGPIPE, TCP_NODELAY, send timeout), peer_closed() probe.
//   Listener       bind + listen (SO_REUSEADDR; EADDRINUSE reported to the caller -> exit 3).
//   head()/chunk() response formatting (Content-Length bodies or chunked streams for SSE).
// No TLS, no HTTP/2.
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace nemo {
namespace http {

using Headers = std::vector<std::pair<std::string, std::string>>;

struct Limits {
    size_t max_header = 64 * 1024;          // request line + headers (+ chunk trailers)
    size_t max_body = size_t(64) << 20;     // decoded body bytes
    int read_timeout_ms = 30000;            // an incomplete request
    int idle_timeout_ms = 300000;           // between keep-alive requests
};

struct Request {
    std::string method, target, path, query, version;
    Headers headers;                        // names lower-cased, values trimmed
    std::string body;
    bool keep_alive = true;
    bool expect_continue = false;
    // First header with this (lower-case) name, or nullptr.
    const std::string* header(std::string_view name) const;
    // Decoded value of a query parameter ("" if absent).
    std::string query_param(std::string_view key) const;
};

class RequestParser {
public:
    explicit RequestParser(const Limits& l) : lim_(l) {}
    // Consumes bytes of ONE request; returns how many were used (stops at Done / Error).
    size_t feed(const char* p, size_t n);
    bool done() const { return st_ == St::Done; }
    bool error() const { return st_ == St::Error; }
    bool headers_done() const { return st_ != St::Head && st_ != St::Error; }
    bool started() const { return st_ != St::Head || !head_.empty(); }
    int error_status() const { return err_status_; }
    const std::string& error_message() const { return err_msg_; }
    Request& request() { return rq_; }
    void reset();

private:
    enum class St { Head, Body, ChunkSize, ChunkData, ChunkCrlf, Trailer, Done, Error };
    bool fail(int status, std::string msg);
    bool parse_head();
    bool line_ready(std::string& line, const char*& p, const char* end, size_t cap);
    Limits lim_;
    St st_ = St::Head;
    std::string head_;
    std::string line_;
    Request rq_;
    uint64_t remaining_ = 0;    // Content-Length / chunk bytes left
    size_t trailer_bytes_ = 0;
    int err_status_ = 0;
    std::string err_msg_;
};

std::string reason_phrase(int status);
// Status line + headers + blank line. content_length < 0: "Transfer-Encoding: chunked".
std::string head(int status, const Headers& h, bool keep_alive, int64_t content_length);
// One chunk of a chunked body ("" -> nothing; use kLastChunk to end the body).
std::string chunk(std::string_view data);
extern const char* const kLastChunk;   // "0\r\n\r\n"
// %XX / '+' decoding of a query component.
std::string url_decode(std::string_view s);
bool iequals(std::string_view a, std::string_view b);

class Conn {
public:
    explicit Conn(int fd);
    ~Conn();
    Conn(const Conn&) = delete;
    Conn& operator=(const Conn&) = delete;
    int fd() const { return fd_; }
    enum Read { kOk = 0, kClosed = -1 };
    // Reads one request into `out`. Returns kOk, kClosed (peer closed / idle timeout / stop
    // before any byte: no response is due), or an HTTP status to answer with (then close).
    // Answers "100 Continue" itself when the client asked for it.
    int read_request(Request& out, const Limits& l, const std::atomic<bool>& stopping);
    bool write_all(std::string_view s);
    // Peer gone (FIN / reset / POLLHUP)? Non-blocking; pipelined bytes do not count.
    bool peer_closed();
    void shutdown_rdwr();
    // After an error response sent before the request body was read (413, 431, ...): stop
    // writing, then read and discard what the client is still uploading (bounded), so it gets
    // to read the response instead of a reset (lingering close).
    void linger_close(int ms, size_t max_bytes);
    bool broken() const { return broken_; }

private:
    int fd_;
    std::string buf_;     // read-ahead (pipelined bytes)
    bool broken_ = false;
};

class Listener {
public:
    ~Listener();
    // 0 on success, else errno (EADDRINUSE: port in use); *err describes it.
    int bind_listen(const std::string& host, int port, std::string* err);
    int fd() const { return fd_; }
    int port() const { return port_; }
    void close();

private:
    int fd_ = -1;
    int port_ = 0;
};

}  // namespace http
}  // namespace nemo
