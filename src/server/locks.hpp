// Process-level locks of `nemo serve` (design §2 "Only one model in memory", §10.5; P4).
//
//   ServerLock  single instance: an exclusive flock(2) on
//               ~/Library/Application Support/NemoEngine/server.lock (override --lock-file /
//               env NEMO_LOCK_FILE), held for the process lifetime. The file (mode 0600) holds
//               {"pid","host","port","started_at","version","admin_token","build"} so the GUI can
//               adopt an orphaned server. A lock held by a live process -> `nemo serve` exits 4;
//               a file nobody flocks (crash / SIGKILL) is stale and simply taken over. Writes are
//               atomic for readers: a complete temp file is locked and renamed over the path (the
//               lock moves to the new inode; acquire re-checks that the inode it locked is the one
//               the path names, so a contender never wins on a replaced file). Removed on a clean
//               exit only while the path still names our inode.
//   DevLock     the repo's real-run mutex (tools/realrun_lock.sh protocol: mkdir
//               $HOME/nemo-engine/.realrun.lockdir + an `owner` line; override --dev-lock-dir /
//               env NEMO_DEV_LOCK_DIR). Held while a model is loaded when model.respect_dev_lock
//               is on. Non-blocking: an existing lockdir fails the load at once with its owner
//               line; one whose owner names a dead pid ("pid=N") is stale and taken over. Released
//               (owner file + rmdir) at unload / shutdown, and by an async-signal-safe hook on a
//               second stop signal or a crash.
#pragma once
#include <sys/types.h>

#include <cstdint>
#include <string>

#include "server/json.hpp"

namespace nemo {
namespace server {

std::string default_server_lock_path();   // $HOME/Library/Application Support/NemoEngine/server.lock
std::string default_dev_lock_dir();       // $HOME/nemo-engine/.realrun.lockdir

class ServerLock {
public:
    enum Result { kOk, kHeld, kError };
    ServerLock() = default;
    ServerLock(const ServerLock&) = delete;
    ServerLock& operator=(const ServerLock&) = delete;
    ~ServerLock() { release(); }
    // Creates the parent directory (0700 when new) and the file (0600) and takes
    // LOCK_EX | LOCK_NB. kHeld: another process holds it; *holder = its JSON (null when the file
    // could not be parsed, e.g. the holder has not written it yet). kError: *err.
    Result acquire(const std::string& path, json::Value* holder, std::string* err);
    // Replaces the file atomically (temp file + flock + rename; the lock moves with it).
    bool write(const std::string& text, std::string* err);
    // Unlinks the file if the path still names our inode, then drops the lock. Idempotent.
    void release();
    bool held() const { return fd_ >= 0; }
    const std::string& path() const { return path_; }

private:
    int fd_ = -1;
    std::string path_;
    dev_t dev_ = 0;
    ino_t ino_ = 0;
};

// The server.lock document (one JSON object, key order as in the GUI contract).
std::string server_lock_json(int pid, const std::string& host, int port, int64_t started_at, const std::string& version,
                             const std::string& admin_token, const std::string& build);

class DevLock {
public:
    enum Result { kOk, kHeld, kError };
    DevLock() = default;
    DevLock(const DevLock&) = delete;
    DevLock& operator=(const DevLock&) = delete;
    ~DevLock() { release(); }
    // mkdir(dir) + dir/owner = owner_line. kHeld: *owner = the holder's owner line (trimmed; ""
    // when the file is missing / still being written). A lockdir whose owner line names a dead
    // pid is removed and the mkdir retried once (stale lock).
    Result acquire(const std::string& dir, const std::string& owner_line, std::string* owner, std::string* err);
    // Removes owner + the directory if it is still ours (owner line unchanged). Idempotent.
    void release();
    bool held() const { return held_; }
    const std::string& dir() const { return dir_; }
    const std::string& owner() const { return owner_; }   // our owner line while held
    // Async-signal-safe (unlink + rmdir of the paths recorded at acquire): for the crash / second
    // stop signal paths, where release() cannot run.
    static void signal_cleanup();

private:
    bool held_ = false;
    std::string dir_, owner_;
};

// "HH:MM:SS pid=N <what>" (the realrun_lock.sh owner line format, local time).
std::string dev_lock_owner_line(const std::string& what);
// The pid named by an owner line ("pid=N"), or 0.
int owner_pid(const std::string& owner_line);

}  // namespace server
}  // namespace nemo
