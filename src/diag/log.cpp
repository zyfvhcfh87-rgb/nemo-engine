#include "diag/log.hpp"

#include <cmath>
#include <cstring>

#include <unistd.h>
#if defined(__APPLE__)
#include <mach/mach.h>
#endif

namespace nemo {
namespace diag {

const char* level_name(Level l) {
    switch (l) {
        case Level::Error: return "error";
        case Level::Warn: return "warn";
        case Level::Info: return "info";
        case Level::Debug: return "debug";
        case Level::Trace: return "trace";
    }
    return "?";
}

bool parse_level(const std::string& s, Level* out) {
    static const char* names[] = {"error", "warn", "info", "debug", "trace"};
    for (int i = 0; i < 5; ++i)
        if (s == names[i]) { *out = static_cast<Level>(i); return true; }
    return false;
}

// ---- Json -------------------------------------------------------------------------
std::string Json::escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 2);
    o += '"';
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20 || c == 0x7f) {
                    char b[8];
                    std::snprintf(b, sizeof b, "\\u%04x", c);
                    o += b;
                } else {
                    o += char(c);   // UTF-8 passes through; invalid bytes are the caller's problem
                }
        }
    }
    o += '"';
    return o;
}

void Json::key(const char* k) {
    if (!body_.empty()) body_ += ',';
    body_ += '"';
    body_ += k;
    body_ += "\":";
}
Json& Json::num(const char* k, double v) {
    key(k);
    if (!std::isfinite(v)) { body_ += "null"; return *this; }
    char b[40];
    std::snprintf(b, sizeof b, "%.6g", v);
    body_ += b;
    return *this;
}
Json& Json::i64(const char* k, int64_t v) { key(k); body_ += std::to_string(v); return *this; }
Json& Json::u64(const char* k, uint64_t v) { key(k); body_ += std::to_string(v); return *this; }
Json& Json::b(const char* k, bool v) { key(k); body_ += v ? "true" : "false"; return *this; }
Json& Json::str(const char* k, const std::string& v) { key(k); body_ += escape(v); return *this; }
Json& Json::raw(const char* k, const std::string& json) { key(k); body_ += json.empty() ? "null" : json; return *this; }
Json& Json::ints(const char* k, const std::vector<int32_t>& v) {
    key(k);
    body_ += '[';
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) body_ += ',';
        body_ += std::to_string(v[i]);
    }
    body_ += ']';
    return *this;
}

// ---- EventLog ---------------------------------------------------------------------
EventLog::EventLog() : t0_(std::chrono::steady_clock::now()) {
    wall0_us_ = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count();
}

EventLog::~EventLog() {
    std::lock_guard<std::mutex> g(mu_);
    flush_locked();
    if (f_) std::fclose(f_);
    f_ = nullptr;
}

// Writes the in-memory pending lines and flushes stdio: after this returns, every event so
// far is in the kernel's page cache (a later crash cannot lose it).
void EventLog::flush_locked() {
    if (!f_) return;
    if (!pending_.empty()) {
        std::fwrite(pending_.data(), 1, pending_.size(), f_);
        pending_.clear();
    }
    std::fflush(f_);
}

int64_t EventLog::now_us() const {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0_).count();
}

bool EventLog::open(const std::string& path, Level level, const std::vector<std::string>& argv, std::string* err) {
    level_ = level;
    path_ = path;
    if (!path.empty()) {
        std::FILE* f = std::fopen(path.c_str(), "w");
        if (!f) {
            if (err) *err = "cannot open log file '" + path + "': " + std::strerror(errno);
            return false;
        }
        std::setvbuf(f, nullptr, _IOFBF, 1 << 20);
        std::lock_guard<std::mutex> g(mu_);
        f_ = f;
    }
    std::string a = "[";
    for (size_t i = 0; i < argv.size(); ++i) a += (i ? "," : "") + Json::escape(argv[i]);
    a += "]";
    Json j;
    j.str("schema", kSchema).i64("wall_epoch_us", wall0_us_).i64("pid", int64_t(getpid())).raw("argv", a);
#ifdef NEMO_BUILD_ID
    j.str("build", NEMO_BUILD_ID);
#else
    j.str("build", "unknown");
#endif
    j.str("level", level_name(level));
    // log_open is written whatever the level (it anchors the timeline).
    const Level keep = level_;
    if (!enabled(Level::Info)) level_ = Level::Info;
    emit(Level::Info, "log_open", j);
    level_ = keep;
    return true;
}

void EventLog::emit(Level l, const char* ev, const Json& fields) { emit_impl(l, ev, fields, nullptr, nullptr); }

void EventLog::set_sink(Sink s, Level sink_level) {
    std::lock_guard<std::mutex> g(mu_);
    sink_ = std::move(s);
    sink_level_ = sink_level;
}

void EventLog::emit_impl(Level l, const char* ev, const Json& fields, const std::string* msg, const Json* ctx) {
    const bool warnish = l == Level::Warn || l == Level::Error;
    const bool to_sink = sink_ && (warnish || static_cast<uint8_t>(l) <= static_cast<uint8_t>(sink_level_));
    if (!warnish && !enabled(l) && !to_sink) return;
    std::lock_guard<std::mutex> g(mu_);
    if (l == Level::Warn) ++n_warn_;
    if (l == Level::Error) ++n_error_;
    const int64_t t = now_us();
    if ((f_ && enabled(l)) || to_sink) {
        std::string line;
        line.reserve(64 + fields.body().size());
        line += "{\"t\":";
        line += std::to_string(t);
        line += ",\"ev\":\"";
        line += ev;
        line += "\",\"lvl\":\"";
        line += level_name(l);
        line += '"';
        if (!fields.empty()) {
            line += ',';
            line += fields.body();
        }
        line += '}';
        if (to_sink && sink_) sink_(l, ev, line);   // re-checked under the lock
        if (f_ && enabled(l)) {
            line += '\n';
            // Buffered in memory: no disk write happens inside a timed layer/kernel. The driver
            // flushes at step boundaries; warn/error flush at once (they matter most on a crash).
            pending_ += line;
            if (warnish) flush_locked();
        }
    }
    if (warnish && mirror_) {
        if (msg)
            std::fprintf(stderr, "nemo: %s: %s%s%s\n", level_name(l), msg->c_str(), ctx && !ctx->empty() ? " " : "",
                         ctx && !ctx->empty() ? ctx->text().c_str() : "");
        else
            std::fprintf(stderr, "nemo: %s: %s\n", level_name(l), fields.text().c_str());
        std::fflush(stderr);
    }
}

void EventLog::warn(const std::string& msg, const Json& ctx) {
    Json j;
    j.str("msg", msg);
    if (!ctx.empty()) j.obj("ctx", ctx);
    emit_impl(Level::Warn, "warn", j, &msg, &ctx);
}

void EventLog::error(const std::string& msg, const Json& ctx) {
    Json j;
    j.str("msg", msg);
    if (!ctx.empty()) j.obj("ctx", ctx);
    emit_impl(Level::Error, "error", j, &msg, &ctx);
}

void EventLog::flush() {
    std::lock_guard<std::mutex> g(mu_);
    flush_locked();
}

void EventLog::maybe_flush(size_t limit) {
    std::lock_guard<std::mutex> g(mu_);
    if (pending_.size() >= limit) flush_locked();
}

int EventLog::fd() const { return f_ ? fileno(f_) : -1; }

ProcMem proc_mem() {
    ProcMem m;
#if defined(__APPLE__)
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
        m.rss = info.resident_size;
        m.footprint = info.phys_footprint;
    }
#endif
    return m;
}

}  // namespace diag
}  // namespace nemo
