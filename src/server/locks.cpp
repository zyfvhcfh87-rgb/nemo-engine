#include "server/locks.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <thread>

namespace nemo {
namespace server {

namespace {

std::string home() {
    const char* h = std::getenv("HOME");
    return h && *h ? std::string(h) : std::string("/tmp");
}

std::string parent_of(const std::string& p) {
    const size_t s = p.find_last_of('/');
    if (s == std::string::npos) return ".";
    return s == 0 ? "/" : p.substr(0, s);
}

// mkdir -p (new directories get `mode`). false + *err on failure.
bool mkdirs(const std::string& dir, mode_t mode, std::string* err) {
    if (dir.empty()) return true;
    for (size_t i = 1; i <= dir.size(); ++i) {
        if (i != dir.size() && dir[i] != '/') continue;
        const std::string d = dir.substr(0, i);
        if (::mkdir(d.c_str(), mode) != 0 && errno != EEXIST) {
            *err = "cannot create " + d + ": " + std::strerror(errno);
            return false;
        }
    }
    struct stat st {};
    if (::stat(dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) {
        *err = dir + " is not a directory";
        return false;
    }
    return true;
}

std::string read_fd(int fd) {
    std::string s;
    char buf[4096];
    off_t off = 0;
    for (;;) {
        const ssize_t n = ::pread(fd, buf, sizeof buf, off);
        if (n <= 0) break;
        s.append(buf, size_t(n));
        off += n;
        if (s.size() > (1u << 16)) break;
    }
    return s;
}

std::string read_file(const std::string& p) {
    const int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return "";
    std::string s = read_fd(fd);
    ::close(fd);
    return s;
}

std::string trim(std::string s) {
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '\t')) s.pop_back();
    size_t i = 0;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
    return s.substr(i);
}

bool pid_dead(int pid) { return pid > 0 && ::kill(pid_t(pid), 0) != 0 && errno == ESRCH; }

// rm -rf of a lockdir (flat: realrun_lock.sh only ever writes `owner` into it).
void remove_dir_flat(const std::string& dir) {
    if (DIR* d = ::opendir(dir.c_str())) {
        while (dirent* e = ::readdir(d)) {
            if (std::strcmp(e->d_name, ".") == 0 || std::strcmp(e->d_name, "..") == 0) continue;
            ::unlink((dir + "/" + e->d_name).c_str());
        }
        ::closedir(d);
    }
    ::rmdir(dir.c_str());
}

// Paths for DevLock::signal_cleanup (fixed buffers: read in a signal handler).
char g_dev_owner_path[1024];
char g_dev_dir_path[1024];
std::atomic<int> g_dev_held{0};

}  // namespace

std::string default_server_lock_path() { return home() + "/Library/Application Support/NemoEngine/server.lock"; }
std::string default_dev_lock_dir() { return home() + "/nemo-engine/.realrun.lockdir"; }

// ---- ServerLock ------------------------------------------------------------------------
ServerLock::Result ServerLock::acquire(const std::string& path, json::Value* holder, std::string* err) {
    release();
    *holder = json::Value();
    if (path.empty()) {
        *err = "empty lock file path";
        return kError;
    }
    if (!mkdirs(parent_of(path), 0700, err)) return kError;
    for (int attempt = 0; attempt < 5; ++attempt) {
        const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
        if (fd < 0) {
            *err = "cannot open " + path + ": " + std::strerror(errno);
            return kError;
        }
        if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
            const int e = errno;
            if (e != EWOULDBLOCK) {
                ::close(fd);
                *err = "flock " + path + ": " + std::strerror(e);
                return kError;
            }
            // held: the holder writes its JSON right after taking the lock (by renaming a complete
            // file over the path, so read the path, not this fd); give it a moment
            for (int i = 0; i < 20; ++i) {
                json::Value v;
                if (json::parse(read_file(path), &v) && v.is_object()) {
                    *holder = std::move(v);
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            ::close(fd);
            return kHeld;
        }
        // the path may have been unlinked / replaced between open and flock: lock the inode the
        // path names now, or another instance could lock a fresh file next to ours
        struct stat a {}, b {};
        if (::fstat(fd, &a) != 0 || ::stat(path.c_str(), &b) != 0 || a.st_dev != b.st_dev || a.st_ino != b.st_ino) {
            ::close(fd);
            continue;
        }
        ::fchmod(fd, 0600);
        fd_ = fd;
        path_ = path;
        dev_ = a.st_dev;
        ino_ = a.st_ino;
        return kOk;
    }
    *err = "lock file " + path + " keeps changing";
    return kError;
}

bool ServerLock::write(const std::string& text, std::string* err) {
    if (fd_ < 0) {
        *err = "server lock not held";
        return false;
    }
    // Atomic for readers (the GUI reads port + token from it): a complete temp file, locked, then
    // renamed over the path -- the path always names a whole JSON (the old or the new one). The
    // lock moves with it: we lock the new inode before the rename and drop the old one after; a
    // contender that locks the old inode in between fails acquire's inode check and retries.
    const std::string tmp = path_ + ".tmp." + std::to_string(int(getpid()));
    const int t = ::open(tmp.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (t < 0) {
        *err = "cannot create " + tmp + ": " + std::strerror(errno);
        return false;
    }
    size_t off = 0;
    bool ok = true;
    while (ok && off < text.size()) {
        const ssize_t n = ::write(t, text.data() + off, text.size() - off);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) ok = false;
        else off += size_t(n);
    }
    struct stat a {};
    if (ok) ok = ::fchmod(t, 0600) == 0 && ::flock(t, LOCK_EX | LOCK_NB) == 0 && ::fstat(t, &a) == 0;
    if (ok) ok = ::rename(tmp.c_str(), path_.c_str()) == 0;
    if (!ok) {
        *err = "write " + path_ + ": " + std::strerror(errno);
        ::close(t);
        ::unlink(tmp.c_str());
        return false;
    }
    ::close(fd_);   // releases the old (now unlinked) inode
    fd_ = t;
    dev_ = a.st_dev;
    ino_ = a.st_ino;
    return true;
}

void ServerLock::release() {
    if (fd_ < 0) return;
    struct stat b {};
    if (::stat(path_.c_str(), &b) == 0 && b.st_dev == dev_ && b.st_ino == ino_) ::unlink(path_.c_str());
    ::close(fd_);   // drops the flock
    fd_ = -1;
}

std::string server_lock_json(int pid, const std::string& host, int port, int64_t started_at, const std::string& version,
                             const std::string& admin_token, const std::string& build) {
    json::Value v = json::Value::object();
    v.set("pid", int64_t(pid));
    v.set("host", host);
    v.set("port", int64_t(port));
    v.set("started_at", started_at);
    v.set("version", version);
    v.set("admin_token", admin_token);
    v.set("build", build);
    return json::dump(v) + "\n";
}

// ---- DevLock --------------------------------------------------------------------------------
std::string dev_lock_owner_line(const std::string& what) {
    const std::time_t t = std::time(nullptr);
    std::tm lt {};
    localtime_r(&t, &lt);
    char ts[16];
    std::strftime(ts, sizeof ts, "%H:%M:%S", &lt);
    return std::string(ts) + " pid=" + std::to_string(int(getpid())) + " " + what;
}

int owner_pid(const std::string& line) {
    const size_t p = line.find("pid=");
    if (p == std::string::npos) return 0;
    long v = 0;
    size_t i = p + 4, n = 0;
    while (i < line.size() && line[i] >= '0' && line[i] <= '9' && n < 9) {
        v = v * 10 + (line[i] - '0');
        ++i;
        ++n;
    }
    return n ? int(v) : 0;
}

DevLock::Result DevLock::acquire(const std::string& dir, const std::string& owner_line, std::string* owner, std::string* err) {
    if (held_) {
        if (dir == dir_) return kOk;
        release();
    }
    owner->clear();
    if (dir.empty()) {
        *err = "empty dev lock path";
        return kError;
    }
    if (!mkdirs(parent_of(dir), 0755, err)) return kError;
    for (int attempt = 0; attempt < 2; ++attempt) {
        if (::mkdir(dir.c_str(), 0755) == 0) {
            const std::string text = owner_line + "\n";
            const std::string op = dir + "/owner";
            const int fd = ::open(op.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
            if (fd >= 0) {
                (void)!::write(fd, text.data(), text.size());
                ::close(fd);
            }
            held_ = true;
            dir_ = dir;
            owner_ = owner_line;
            std::snprintf(g_dev_owner_path, sizeof g_dev_owner_path, "%s", op.c_str());
            std::snprintf(g_dev_dir_path, sizeof g_dev_dir_path, "%s", dir.c_str());
            g_dev_held.store(op.size() < sizeof g_dev_owner_path ? 1 : 0);
            return kOk;
        }
        if (errno != EEXIST) {
            *err = "cannot create " + dir + ": " + std::strerror(errno);
            return kError;
        }
        // held: realrun_lock.sh writes the owner right after its mkdir; give it a moment
        std::string line;
        for (int i = 0; i < 8 && line.empty(); ++i) {
            line = trim(read_file(dir + "/owner"));
            if (line.empty()) std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
        *owner = line;
        const int pid = owner_pid(line);
        if (attempt == 0 && pid > 0 && pid != int(getpid()) && pid_dead(pid)) {
            remove_dir_flat(dir);   // stale: its holder is gone (crash / SIGKILL)
            continue;
        }
        return kHeld;
    }
    return kHeld;
}

void DevLock::release() {
    if (!held_) return;
    g_dev_held.store(0);
    held_ = false;
    // only if it is still ours (someone may have removed it and another holder taken it)
    const std::string cur = trim(read_file(dir_ + "/owner"));
    if (cur.empty() || cur == owner_) remove_dir_flat(dir_);
    owner_.clear();
}

void DevLock::signal_cleanup() {
    if (g_dev_held.exchange(0) == 0) return;
    ::unlink(g_dev_owner_path);
    ::rmdir(g_dev_dir_path);
}

}  // namespace server
}  // namespace nemo
