#include "server/http.hpp"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>

namespace nemo {
namespace http {

const char* const kLastChunk = "0\r\n\r\n";

bool iequals(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::tolower(static_cast<unsigned char>(a[i])) != std::tolower(static_cast<unsigned char>(b[i]))) return false;
    return true;
}

static std::string lower(std::string_view s) {
    std::string o(s);
    for (char& c : o) c = char(std::tolower(static_cast<unsigned char>(c)));
    return o;
}

static std::string trim(std::string_view s) {
    size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t')) ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t')) --e;
    return std::string(s.substr(b, e - b));
}

static bool is_tchar(char c) {
    if (std::isalnum(static_cast<unsigned char>(c))) return true;
    return std::strchr("!#$%&'*+-.^_`|~", c) != nullptr && c != 0;
}

std::string url_decode(std::string_view s) {
    std::string o;
    o.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '+') {
            o += ' ';
        } else if (c == '%' && i + 2 < s.size() && std::isxdigit(static_cast<unsigned char>(s[i + 1])) &&
                   std::isxdigit(static_cast<unsigned char>(s[i + 2]))) {
            o += char(std::stoi(std::string(s.substr(i + 1, 2)), nullptr, 16));
            i += 2;
        } else {
            o += c;
        }
    }
    return o;
}

const std::string* Request::header(std::string_view name) const {
    for (const auto& h : headers)
        if (h.first == name) return &h.second;
    return nullptr;
}

std::string Request::query_param(std::string_view key) const {
    std::string_view q = query;
    while (!q.empty()) {
        const size_t amp = q.find('&');
        const std::string_view kv = q.substr(0, amp);
        const size_t eq = kv.find('=');
        if (url_decode(kv.substr(0, eq)) == key) return eq == std::string_view::npos ? "" : url_decode(kv.substr(eq + 1));
        if (amp == std::string_view::npos) break;
        q.remove_prefix(amp + 1);
    }
    return "";
}

// ---- RequestParser -----------------------------------------------------------------
void RequestParser::reset() {
    st_ = St::Head;
    head_.clear();
    line_.clear();
    rq_ = Request{};
    remaining_ = 0;
    trailer_bytes_ = 0;
    err_status_ = 0;
    err_msg_.clear();
}

bool RequestParser::fail(int status, std::string msg) {
    st_ = St::Error;
    err_status_ = status;
    err_msg_ = std::move(msg);
    return false;
}

bool RequestParser::parse_head() {
    std::vector<std::string_view> lines;
    std::string_view h = head_;
    while (!h.empty()) {
        const size_t nl = h.find('\n');
        std::string_view l = h.substr(0, nl);
        if (!l.empty() && l.back() == '\r') l.remove_suffix(1);
        lines.push_back(l);
        if (nl == std::string_view::npos) break;
        h.remove_prefix(nl + 1);
    }
    while (!lines.empty() && lines.back().empty()) lines.pop_back();
    if (lines.empty()) return fail(400, "empty request");
    // request line: method SP target SP version
    const std::string_view rl = lines[0];
    const size_t s1 = rl.find(' ');
    const size_t s2 = s1 == std::string_view::npos ? s1 : rl.find(' ', s1 + 1);
    if (s1 == std::string_view::npos || s2 == std::string_view::npos || rl.find(' ', s2 + 1) != std::string_view::npos)
        return fail(400, "malformed request line");
    rq_.method = std::string(rl.substr(0, s1));
    rq_.target = std::string(rl.substr(s1 + 1, s2 - s1 - 1));
    rq_.version = std::string(rl.substr(s2 + 1));
    if (rq_.method.empty()) return fail(400, "empty method");
    for (char c : rq_.method)
        if (!is_tchar(c)) return fail(400, "bad method");
    if (rq_.target.empty()) return fail(400, "empty request target");
    if (rq_.version.compare(0, 5, "HTTP/") != 0) return fail(400, "bad HTTP version");
    if (rq_.version != "HTTP/1.1" && rq_.version != "HTTP/1.0") return fail(505, "HTTP version not supported");
    std::string_view tg = rq_.target;
    if (tg.compare(0, 7, "http://") == 0 || tg.compare(0, 8, "https://") == 0) {   // absolute-form
        const size_t p = tg.find('/', tg.find("//") + 2);
        tg = p == std::string_view::npos ? std::string_view("/") : tg.substr(p);
    }
    const size_t qm = tg.find('?');
    rq_.path = std::string(tg.substr(0, qm));
    if (qm != std::string_view::npos) rq_.query = std::string(tg.substr(qm + 1));
    if (rq_.path.empty() || (rq_.path[0] != '/' && rq_.path != "*")) return fail(400, "bad request target");
    // headers
    for (size_t i = 1; i < lines.size(); ++i) {
        const std::string_view l = lines[i];
        if (l.empty()) break;
        if (l[0] == ' ' || l[0] == '\t') return fail(400, "obsolete header line folding");
        const size_t c = l.find(':');
        if (c == std::string_view::npos || c == 0) return fail(400, "malformed header line");
        for (size_t k = 0; k < c; ++k)
            if (!is_tchar(l[k])) return fail(400, "bad header name");
        rq_.headers.emplace_back(lower(l.substr(0, c)), trim(l.substr(c + 1)));
    }
    const bool v11 = rq_.version == "HTTP/1.1";
    rq_.keep_alive = v11;
    if (const std::string* cn = rq_.header("connection")) {
        const std::string v = lower(*cn);
        if (v.find("close") != std::string::npos) rq_.keep_alive = false;
        else if (v.find("keep-alive") != std::string::npos) rq_.keep_alive = true;
    }
    const std::string* te = rq_.header("transfer-encoding");
    bool have_cl = false;
    uint64_t cl = 0;
    for (const auto& hv : rq_.headers) {
        if (hv.first != "content-length") continue;
        const std::string& v = hv.second;
        if (v.empty() || v.size() > 19) return fail(400, "bad Content-Length");
        uint64_t x = 0;
        for (char ch : v) {
            if (ch < '0' || ch > '9') return fail(400, "bad Content-Length");
            x = x * 10 + uint64_t(ch - '0');
        }
        if (have_cl && x != cl) return fail(400, "conflicting Content-Length headers");
        have_cl = true;
        cl = x;
    }
    if (te && have_cl) return fail(400, "both Transfer-Encoding and Content-Length");
    if (const std::string* ex = rq_.header("expect")) {
        if (!iequals(*ex, "100-continue")) return fail(417, "unsupported expectation");
        rq_.expect_continue = v11;
    }
    if (te) {
        const std::string v = lower(*te);
        if (trim(v) != "chunked") return fail(501, "unsupported transfer coding '" + *te + "'");
        st_ = St::ChunkSize;
        return true;
    }
    if (have_cl) {
        if (cl > lim_.max_body) return fail(413, "request body too large");
        remaining_ = cl;
        rq_.body.reserve(size_t(cl));
        st_ = cl ? St::Body : St::Done;
        return true;
    }
    st_ = St::Done;
    return true;
}

bool RequestParser::line_ready(std::string& line, const char*& p, const char* end, size_t cap) {
    while (p < end) {
        const char c = *p++;
        if (c == '\n') {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            return true;
        }
        line += c;
        if (line.size() > cap) {
            fail(400, "line too long");
            return false;
        }
    }
    return false;
}

size_t RequestParser::feed(const char* data, size_t n) {
    const char* p = data;
    const char* end = data + n;
    while (p < end && st_ != St::Done && st_ != St::Error) {
        switch (st_) {
            case St::Head: {
                const char c = *p++;
                if (head_.empty() && (c == '\r' || c == '\n')) break;   // leading empty lines
                head_ += c;
                if (head_.size() > lim_.max_header) {
                    fail(431, "request header fields too large");
                    break;
                }
                const size_t L = head_.size();
                if (c == '\n' && ((L >= 2 && head_[L - 2] == '\n') || (L >= 3 && head_[L - 2] == '\r' && head_[L - 3] == '\n')))
                    parse_head();
                break;
            }
            case St::Body: {
                const size_t take = size_t(std::min<uint64_t>(remaining_, uint64_t(end - p)));
                rq_.body.append(p, take);
                p += take;
                remaining_ -= take;
                if (!remaining_) st_ = St::Done;
                break;
            }
            case St::ChunkSize: {
                if (!line_ready(line_, p, end, 4096)) break;
                std::string_view l = line_;
                const size_t semi = l.find(';');
                const std::string hex = trim(l.substr(0, semi));
                if (hex.empty() || hex.size() > 15) {
                    fail(400, "bad chunk size");
                    break;
                }
                uint64_t sz = 0;
                for (char ch : hex) {
                    if (!std::isxdigit(static_cast<unsigned char>(ch))) {
                        fail(400, "bad chunk size");
                        break;
                    }
                    sz = sz * 16 + uint64_t(std::isdigit(static_cast<unsigned char>(ch)) ? ch - '0' : std::tolower(ch) - 'a' + 10);
                }
                if (st_ == St::Error) break;
                line_.clear();
                if (sz == 0) {
                    st_ = St::Trailer;
                    break;
                }
                if (rq_.body.size() + sz > lim_.max_body) {
                    fail(413, "request body too large");
                    break;
                }
                remaining_ = sz;
                st_ = St::ChunkData;
                break;
            }
            case St::ChunkData: {
                const size_t take = size_t(std::min<uint64_t>(remaining_, uint64_t(end - p)));
                rq_.body.append(p, take);
                p += take;
                remaining_ -= take;
                if (!remaining_) st_ = St::ChunkCrlf;
                break;
            }
            case St::ChunkCrlf: {
                if (!line_ready(line_, p, end, 2)) break;
                if (!line_.empty()) {
                    fail(400, "missing CRLF after chunk data");
                    break;
                }
                st_ = St::ChunkSize;
                break;
            }
            case St::Trailer: {
                const size_t before = line_.size();
                const char* p0 = p;
                if (!line_ready(line_, p, end, lim_.max_header)) {
                    trailer_bytes_ += size_t(p - p0) - (line_.size() - before > size_t(p - p0) ? 0 : 0);
                    if (trailer_bytes_ > lim_.max_header) fail(431, "trailer too large");
                    break;
                }
                trailer_bytes_ += size_t(p - p0);
                if (trailer_bytes_ > lim_.max_header) {
                    fail(431, "trailer too large");
                    break;
                }
                if (line_.empty()) st_ = St::Done;
                line_.clear();
                break;
            }
            default: break;
        }
    }
    return size_t(p - data);
}

// ---- formatting --------------------------------------------------------------------
std::string reason_phrase(int s) {
    switch (s) {
        case 100: return "Continue";
        case 200: return "OK";
        case 202: return "Accepted";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 408: return "Request Timeout";
        case 409: return "Conflict";
        case 411: return "Length Required";
        case 413: return "Payload Too Large";
        case 415: return "Unsupported Media Type";
        case 417: return "Expectation Failed";
        case 429: return "Too Many Requests";
        case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 503: return "Service Unavailable";
        case 505: return "HTTP Version Not Supported";
        default: return "Status";
    }
}

std::string head(int status, const Headers& h, bool keep_alive, int64_t content_length) {
    std::string o = "HTTP/1.1 " + std::to_string(status) + " " + reason_phrase(status) + "\r\n";
    for (const auto& kv : h) o += kv.first + ": " + kv.second + "\r\n";
    o += keep_alive ? "Connection: keep-alive\r\n" : "Connection: close\r\n";
    if (content_length >= 0) o += "Content-Length: " + std::to_string(content_length) + "\r\n";
    else o += "Transfer-Encoding: chunked\r\n";
    o += "\r\n";
    return o;
}

std::string chunk(std::string_view data) {
    if (data.empty()) return std::string();
    char b[32];
    std::snprintf(b, sizeof b, "%zx\r\n", data.size());
    std::string o = b;
    o.append(data.data(), data.size());
    o += "\r\n";
    return o;
}

// ---- Conn --------------------------------------------------------------------------
Conn::Conn(int fd) : fd_(fd) {
    int one = 1;
    setsockopt(fd_, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
#ifdef SO_NOSIGPIPE
    setsockopt(fd_, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#endif
    timeval tv{};
    tv.tv_sec = 10;   // a client that stops reading for 10 s is treated as gone
    setsockopt(fd_, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
}

Conn::~Conn() {
    if (fd_ >= 0) ::close(fd_);
}

void Conn::shutdown_rdwr() {
    if (fd_ >= 0) ::shutdown(fd_, SHUT_RDWR);
}

void Conn::linger_close(int ms, size_t max_bytes) {
    if (fd_ < 0) return;
    ::shutdown(fd_, SHUT_WR);   // the response is complete; FIN after it
    const auto t0 = std::chrono::steady_clock::now();
    size_t got = 0;
    char buf[16384];
    while (got < max_bytes) {
        const int left = ms - int(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count());
        if (left <= 0) break;
        pollfd pf{fd_, POLLIN, 0};
        if (::poll(&pf, 1, left) <= 0) break;
        const ssize_t k = ::recv(fd_, buf, sizeof buf, 0);
        if (k <= 0) break;   // EOF or error: the client is done
        got += size_t(k);
    }
}

bool Conn::write_all(std::string_view s) {
    if (broken_) return false;
    size_t off = 0;
    while (off < s.size()) {
        const ssize_t w = ::send(fd_, s.data() + off, s.size() - off, 0);
        if (w < 0) {
            if (errno == EINTR) continue;
            broken_ = true;   // EPIPE / ECONNRESET / send timeout (EAGAIN)
            return false;
        }
        off += size_t(w);
    }
    return true;
}

bool Conn::peer_closed() {
    if (broken_) return true;
    pollfd pf{fd_, POLLIN, 0};
    const int r = ::poll(&pf, 1, 0);
    if (r <= 0) return false;
    if (pf.revents & (POLLHUP | POLLERR | POLLNVAL)) return true;
    if (pf.revents & POLLIN) {
        char c;
        const ssize_t k = ::recv(fd_, &c, 1, MSG_PEEK | MSG_DONTWAIT);
        if (k == 0) return true;
        if (k < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    }
    return false;
}

int Conn::read_request(Request& out, const Limits& l, const std::atomic<bool>& stopping) {
    RequestParser ps(l);
    using C = std::chrono::steady_clock;
    C::time_point t_last = C::now();
    bool sent_continue = false;
    auto absorb = [&]() {
        if (buf_.empty()) return;
        const size_t used = ps.feed(buf_.data(), buf_.size());
        buf_.erase(0, used);
    };
    absorb();
    char tmp[16384];
    for (;;) {
        if (ps.done()) {
            out = std::move(ps.request());
            return kOk;
        }
        if (ps.error()) return ps.error_status();
        if (ps.headers_done() && ps.request().expect_continue && !sent_continue) {
            sent_continue = true;
            if (!write_all("HTTP/1.1 100 Continue\r\n\r\n")) return kClosed;
        }
        if (stopping.load()) return kClosed;
        const int limit = ps.started() ? l.read_timeout_ms : l.idle_timeout_ms;
        const double waited = std::chrono::duration<double, std::milli>(C::now() - t_last).count();
        if (waited >= limit) return ps.started() ? 408 : kClosed;
        pollfd pf{fd_, POLLIN, 0};
        const int r = ::poll(&pf, 1, 200);
        if (r < 0 && errno != EINTR) return kClosed;
        if (r <= 0) continue;
        const ssize_t k = ::recv(fd_, tmp, sizeof tmp, 0);
        if (k == 0) return ps.started() ? 400 : kClosed;
        if (k < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            return kClosed;
        }
        t_last = C::now();
        const size_t used = ps.feed(tmp, size_t(k));
        if (used < size_t(k)) buf_.append(tmp + used, size_t(k) - used);   // pipelined
    }
}

// ---- Listener ----------------------------------------------------------------------
Listener::~Listener() { close(); }

void Listener::close() {
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
}

int Listener::bind_listen(const std::string& host, int port, std::string* err) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE | AI_NUMERICSERV;
    addrinfo* res = nullptr;
    const std::string ps = std::to_string(port);
    const int g = getaddrinfo(host.empty() ? nullptr : host.c_str(), ps.c_str(), &hints, &res);
    if (g != 0) {
        if (err) *err = "cannot resolve host '" + host + "': " + gai_strerror(g);
        return EINVAL;
    }
    // Prefer IPv4 (127.0.0.1 for "localhost").
    addrinfo* pick = res;
    for (addrinfo* a = res; a; a = a->ai_next)
        if (a->ai_family == AF_INET) { pick = a; break; }
    const int fd = ::socket(pick->ai_family, pick->ai_socktype, pick->ai_protocol);
    if (fd < 0) {
        const int e = errno;
        freeaddrinfo(res);
        if (err) *err = std::string("socket: ") + std::strerror(e);
        return e;
    }
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    if (::bind(fd, pick->ai_addr, pick->ai_addrlen) != 0) {
        const int e = errno;
        ::close(fd);
        freeaddrinfo(res);
        if (err) *err = "bind " + host + ":" + ps + ": " + std::strerror(e);
        return e;
    }
    freeaddrinfo(res);
    if (::listen(fd, 128) != 0) {
        const int e = errno;
        ::close(fd);
        if (err) *err = std::string("listen: ") + std::strerror(e);
        return e;
    }
    sockaddr_storage ss{};
    socklen_t sl = sizeof ss;
    port_ = port;
    if (getsockname(fd, reinterpret_cast<sockaddr*>(&ss), &sl) == 0) {
        if (ss.ss_family == AF_INET) port_ = ntohs(reinterpret_cast<sockaddr_in*>(&ss)->sin_port);
        else if (ss.ss_family == AF_INET6) port_ = ntohs(reinterpret_cast<sockaddr_in6*>(&ss)->sin6_port);
    }
    fd_ = fd;
    return 0;
}

}  // namespace http
}  // namespace nemo
