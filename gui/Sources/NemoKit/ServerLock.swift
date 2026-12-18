import Darwin
import Foundation

// Orphan adoption (design §6 "Process management", §2 "Only one model in memory"; P4 contract with the server):
// `nemo serve` writes ~/Library/Application Support/NemoEngine/server.lock atomically (mode 0600) as
//   {"pid":N,"host":"127.0.0.1","port":P,"started_at":UNIXSEC,"version":"…","admin_token":"…"}
// holds it with flock(2) for its lifetime and removes it on a clean exit. A server left running by a
// crashed or force-quit app is found through that file and either adopted (the GUI attaches with the
// lock's host/port/admin token and supervises it like its own child) or stopped. The GUI never starts a
// second server while a live one holds the lock.
//
// Everything that decides is pure (`OrphanDecision.decide`); the facts come from `ServerLock.probe`
// (file read + flock test + process inspection + /health + /admin/status), which tests drive with
// fixture lock files, a fake process inspector and a stub HTTP server.

// MARK: - the lock document

public struct ServerLockInfo: Sendable, Equatable {
    public var pid: Int32
    public var host: String
    public var port: Int
    public var startedAt: Date?
    public var version: String?
    /// The server's per-launch admin token (`x-nemo-admin`), so an adopting GUI can supervise it.
    public var adminToken: String?

    public init(pid: Int32, host: String = "127.0.0.1", port: Int, startedAt: Date? = nil, version: String? = nil,
                adminToken: String? = nil) {
        self.pid = pid
        self.host = host
        self.port = port
        self.startedAt = startedAt
        self.version = version
        self.adminToken = adminToken
    }

    /// Lenient parse: `pid` (> 0) and `port` (1–65535) are required; `host` defaults to 127.0.0.1;
    /// `started_at` accepts unix seconds (or ms); an empty `admin_token` counts as absent.
    public static func parse(_ data: Data) throws -> ServerLockInfo {
        let v: JSONValue
        do { v = try JSONValue.parse(data) } catch { throw ServerLockError(message: "server.lock is not JSON: \(error)") }
        guard let o = v.objectValue else { throw ServerLockError(message: "server.lock must be a JSON object") }
        guard let pid = o["pid"]?.intValue, pid > 0, pid <= Int64(Int32.max) else {
            throw ServerLockError(message: "server.lock: pid must be a positive integer")
        }
        guard let port = o["port"]?.intValue, (1...65535).contains(port) else {
            throw ServerLockError(message: "server.lock: port must be an integer in 1–65535")
        }
        var info = ServerLockInfo(pid: Int32(pid), port: Int(port))
        if let h = o["host"]?.stringValue, !h.isEmpty { info.host = h }
        if let t = o["started_at"]?.doubleValue, t > 0 { info.startedAt = Date(timeIntervalSince1970: t > 1e11 ? t / 1000 : t) }
        if let s = o["version"]?.stringValue, !s.isEmpty { info.version = s }
        if let k = o["admin_token"]?.stringValue, !k.isEmpty { info.adminToken = k }
        return info
    }

    /// The document as the server writes it (fixtures and the smoke use this).
    public var json: JSONValue {
        var pairs: [(String, JSONValue)] = [("pid", .int(Int64(pid))), ("host", .string(host)), ("port", .int(Int64(port)))]
        if let s = startedAt { pairs.append(("started_at", .int(Int64(s.timeIntervalSince1970)))) }
        if let v = version { pairs.append(("version", .string(v))) }
        if let k = adminToken { pairs.append(("admin_token", .string(k))) }
        return .object(JSONObject(pairs))
    }
}

public struct ServerLockError: Error, Equatable, CustomStringConvertible, Sendable {
    public let message: String
    public var description: String { message }
}

// MARK: - process facts

public struct ProcessFacts: Sendable, Equatable {
    /// `kill(pid, 0)` succeeds (or fails with EPERM: exists, owned by someone else).
    public var alive: Bool
    /// Executable path (`proc_pidpath`); nil when unknown (gone, or no permission).
    public var executablePath: String?

    public init(alive: Bool, executablePath: String? = nil) {
        self.alive = alive
        self.executablePath = executablePath
    }

    /// The executable looks like the engine (`build/nemo`, `Contents/Helpers/nemo`, a renamed `nemo-…`
    /// build). nil = unknown (path not readable).
    public var looksLikeEngine: Bool? {
        guard let p = executablePath else { return nil }
        let name = (p as NSString).lastPathComponent
        return name == "nemo" || name.hasPrefix("nemo-") || name.hasPrefix("nemo_")
    }
}

public protocol ProcessInspector: Sendable {
    func facts(pid: Int32) -> ProcessFacts
}

/// The real process table.
public struct SystemProcessInspector: ProcessInspector {
    public init() {}

    public func facts(pid: Int32) -> ProcessFacts {
        guard pid > 0 else { return ProcessFacts(alive: false) }
        let alive = Darwin.kill(pid, 0) == 0 || errno == EPERM
        guard alive else { return ProcessFacts(alive: false) }
        var buf = [UInt8](repeating: 0, count: 4 * Int(MAXPATHLEN))
        let n = proc_pidpath(pid, &buf, UInt32(buf.count))
        let path = n > 0 ? String(decoding: buf.prefix(Int(n)).prefix { $0 != 0 }, as: UTF8.self) : nil
        return ProcessFacts(alive: true, executablePath: path)
    }
}

// MARK: - facts about one lock file → verdict

public enum HealthFact: Sendable, Equatable {
    case ok(state: String)
    case unreachable(String)
}

public enum StatusFact: Sendable, Equatable {
    /// `/admin/status` with the lock's admin token answered; its `pid`.
    case pid(Int32?)
    /// The admin token was refused (HTTP status).
    case rejected(Int)
    /// Not asked (no token in the lock, /health down) or a transport error.
    case unavailable(String)
}

/// Everything `OrphanDecision.decide` looks at.
public struct OrphanProbe: Sendable, Equatable {
    public var info: ServerLockInfo?
    /// Why the file could not be parsed (only when `info` is nil).
    public var parseError: String?
    /// flock test on the file: true = another process holds the lock, false = nobody does, nil = not tested.
    public var lockHeld: Bool?
    public var process: ProcessFacts
    public var health: HealthFact
    public var status: StatusFact

    public init(info: ServerLockInfo?, parseError: String? = nil, lockHeld: Bool?, process: ProcessFacts,
                health: HealthFact, status: StatusFact) {
        self.info = info
        self.parseError = parseError
        self.lockHeld = lockHeld
        self.process = process
        self.health = health
        self.status = status
    }
}

/// A live server found through server.lock.
public struct OrphanServer: Sendable, Equatable {
    public let info: ServerLockInfo
    /// `/health` state of the server ("ready", "unloaded", …).
    public let state: String
    /// The lock's admin token was accepted and `/admin/status.pid` is the lock's pid: the GUI can supervise it.
    public let adoptable: Bool
    /// Why it cannot be adopted (nil when adoptable).
    public let note: String?

    public init(info: ServerLockInfo, state: String, adoptable: Bool, note: String? = nil) {
        self.info = info
        self.state = state
        self.adoptable = adoptable
        self.note = note
    }

    public var pid: Int32 { info.pid }
    public var host: String { info.host }
    public var port: Int { info.port }
}

public enum OrphanVerdict: Sendable, Equatable {
    /// No lock file, or it belongs to a server this app already supervises.
    case none
    /// Nobody is behind the lock (dead pid, recycled pid, /health down with no flock holder, unreadable file
    /// nobody holds): remove it and continue.
    case stale(ServerLockInfo?, reason: String)
    /// A healthy server: banner with Adopt (when `adoptable`) and Stop it.
    case alive(OrphanServer)
    /// A live process holds the lock but /health does not answer: offer Stop it, keep the file.
    case unresponsive(ServerLockInfo, reason: String)
    /// Cannot tell (an unreadable file that a process holds — e.g. a server writing it right now): leave it alone.
    case indeterminate(String)

    public var orphan: OrphanServer? {
        if case .alive(let o) = self { return o }
        return nil
    }
}

public enum OrphanDecision {
    /// Pure verdict for one probed lock file. `ownPids` = servers this app already supervises (its own child,
    /// an adopted server): their lock is not an orphan.
    ///
    /// The contract calls a lock stale when the pid is dead or /health is unreachable. Two refinements keep a
    /// live server from losing its lock: a recycled pid (alive, but not the engine) is stale too, and a lock
    /// that some process still holds with flock is never stale — it is `unresponsive` (pid known) or
    /// `indeterminate` (unreadable).
    public static func decide(_ p: OrphanProbe, ownPids: Set<Int32> = []) -> OrphanVerdict {
        guard let info = p.info else {
            let why = p.parseError ?? "unreadable"
            if p.lockHeld == true { return .indeterminate("server.lock is held by a process but \(why)") }
            return .stale(nil, reason: "server.lock is \(why)")
        }
        if ownPids.contains(info.pid) { return .none }
        if !p.process.alive {
            return .stale(info, reason: "pid \(info.pid) is not running")
        }
        if p.process.looksLikeEngine == false {
            let name = (p.process.executablePath.map { ($0 as NSString).lastPathComponent }) ?? "?"
            if p.lockHeld == true {
                return .indeterminate("server.lock names pid \(info.pid) (now \(name)) and is still held")
            }
            return .stale(info, reason: "pid \(info.pid) is now \(name), not a NemoEngine server")
        }
        switch p.health {
        case .unreachable(let why):
            if p.lockHeld == true {
                return .unresponsive(info, reason: "pid \(info.pid) holds server.lock but /health on port \(info.port) does not answer (\(why))")
            }
            return .stale(info, reason: "/health on port \(info.port) does not answer (\(why))")
        case .ok(let state):
            switch p.status {
            case .pid(let spid?) where spid == info.pid:
                return .alive(OrphanServer(info: info, state: state, adoptable: true))
            case .pid(let spid):
                let other = spid.map { "pid \($0)" } ?? "no pid"
                return .alive(OrphanServer(info: info, state: state, adoptable: false,
                                           note: "the server on port \(info.port) reports \(other), not the lock's pid \(info.pid)"))
            case .rejected(let code):
                return .alive(OrphanServer(info: info, state: state, adoptable: false,
                                           note: "the server refused the lock's admin token (HTTP \(code))"))
            case .unavailable(let why):
                return .alive(OrphanServer(info: info, state: state, adoptable: false, note: why))
            }
        }
    }
}

// MARK: - the lock file on disk

/// flock(2): in Swift `flock` names the C struct, so the function is bound by its symbol.
@_silgen_name("flock") private func c_flock(_ fd: Int32, _ operation: Int32) -> Int32

public struct ServerLock: Sendable {
    public static var defaultURL: URL { ConfigStore.supportDir.appendingPathComponent("server.lock") }
    /// Kept for callers of the P3 seam.
    public static var path: URL { defaultURL }

    public let url: URL
    public let inspector: any ProcessInspector
    /// URLSession for the probes (tests inject one); nil = a short-timeout ephemeral session.
    public let session: URLSession?
    public let healthTimeout: TimeInterval

    public init(url: URL = ServerLock.defaultURL, inspector: any ProcessInspector = SystemProcessInspector(),
                session: URLSession? = nil, healthTimeout: TimeInterval = 2) {
        self.url = url
        self.inspector = inspector
        self.session = session
        self.healthTimeout = healthTimeout
    }

    public enum ReadResult: Sendable, Equatable {
        case absent
        case unreadable(String)
        case parsed(ServerLockInfo, Data)
    }

    /// The file as it is now (at most 64 KiB are read; a real lock is ~200 bytes).
    public func read() -> ReadResult {
        guard FileManager.default.fileExists(atPath: url.path) else { return .absent }
        guard let h = FileHandle(forReadingAtPath: url.path) else { return .unreadable("not readable") }
        defer { try? h.close() }
        let data = (try? h.read(upToCount: 64 << 10)) ?? Data()
        do { return .parsed(try ServerLockInfo.parse(data), data) } catch { return .unreadable("\(error)") }
    }

    /// flock test: can a shared lock be taken right now? (The server holds an exclusive one for its lifetime.)
    /// true = held by another process, false = free, nil = cannot tell (open failed, other errno).
    public func isHeld() -> Bool? {
        let fd = Darwin.open(url.path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
        guard fd >= 0 else { return nil }
        defer { Darwin.close(fd) }
        if c_flock(fd, LOCK_SH | LOCK_NB) == 0 {
            _ = c_flock(fd, LOCK_UN)
            return false
        }
        return errno == EWOULDBLOCK ? true : nil
    }

    /// Gathers the facts about the current lock file; nil when there is no file.
    public func probe() async -> OrphanProbe? {
        let held: Bool?
        let info: ServerLockInfo
        switch read() {
        case .absent:
            return nil
        case .unreadable(let why):
            return OrphanProbe(info: nil, parseError: why, lockHeld: isHeld(), process: ProcessFacts(alive: false),
                               health: .unreachable("no lock data"), status: .unavailable("no lock data"))
        case .parsed(let i, _):
            info = i
            held = isHeld()
        }
        let proc = inspector.facts(pid: info.pid)
        guard proc.alive, proc.looksLikeEngine != false else {
            return OrphanProbe(info: info, lockHeld: held, process: proc, health: .unreachable("not probed"),
                               status: .unavailable("not probed"))
        }
        let client = AdminClient(port: info.port, adminToken: info.adminToken ?? "", session: session ?? Self.probeSession(healthTimeout))
        let health: HealthFact
        do {
            health = .ok(state: try await client.health())
        } catch {
            health = .unreachable("\(error)")
        }
        var status = StatusFact.unavailable("the lock carries no admin token")
        if case .ok = health, info.adminToken != nil {
            do {
                let s = try await client.status()
                status = .pid(s.pid.map { Int32(truncatingIfNeeded: $0) })
            } catch let e as AdminError where e.status == 401 || e.status == 403 {
                status = .rejected(e.status)
            } catch {
                status = .unavailable("/admin/status: \(error)")
            }
        }
        return OrphanProbe(info: info, lockHeld: held, process: proc, health: health, status: status)
    }

    /// Probe + decide. A stale lock is removed here (only if the file still holds what was probed and nobody
    /// holds the flock), so the caller can start its own server right after.
    public func scan(ownPids: Set<Int32> = []) async -> OrphanVerdict {
        guard let p = await probe() else { return .none }
        let v = OrphanDecision.decide(p, ownPids: ownPids)
        if case .stale(let info, _) = v { removeStale(expected: info) }
        return v
    }

    /// The P3 seam, now real: the live orphan, if any (stale locks are cleaned up on the way).
    public func findOrphan(ownPids: Set<Int32> = []) async -> OrphanServer? {
        await scan(ownPids: ownPids).orphan
    }

    /// Removes the lock if it is still the stale one (`expected` nil = an unreadable file) and nobody holds it.
    @discardableResult
    public func removeStale(expected: ServerLockInfo?) -> Bool {
        if isHeld() == true { return false }
        switch read() {
        case .absent: return false
        case .parsed(let now, _): if now != expected { return false }
        case .unreadable: if expected != nil { return false }
        }
        return (try? FileManager.default.removeItem(at: url)) != nil
    }

    static func probeSession(_ timeout: TimeInterval) -> URLSession {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = timeout
        cfg.timeoutIntervalForResource = timeout * 2
        cfg.connectionProxyDictionary = [:]
        return URLSession(configuration: cfg)
    }
}

// MARK: - a supervised server the GUI did not spawn

/// What AppModel supervises: its own `ServerProcess` child, or an adopted orphan.
public protocol ServerHandle: AnyObject, Sendable {
    var pid: Int32? { get }
    var isRunning: Bool { get }
    var events: AsyncStream<ServerEvent> { get }
    /// True for an adopted server (no stdout/stderr pipes; exit status inferred).
    var isAdopted: Bool { get }
    @discardableResult func signal(_ sig: Int32) -> Bool
    func terminate(grace: TimeInterval) async -> ServerExit
    func waitForExit() async -> ServerExit
}

extension ServerProcess: ServerHandle {
    public var isAdopted: Bool { false }
}

/// An orphaned `nemo serve` the GUI attached to. Its stdout/stderr went to the old app, so the lifecycle comes
/// from /admin/* (AppModel) and from watching the pid here: `.spawned` + `.listening` are synthesised at
/// `start()`, `.exited` when the pid goes away. The exit status is not observable for a non-child, so it is
/// inferred: a stop this app asked for (SIGTERM) is a clean exit, SIGKILL after the grace period is a kill, and
/// otherwise a removed server.lock means a clean exit (the server removes it on the way out, e.g. after
/// `POST /admin/shutdown` from elsewhere) and a lock left behind means it died (exit 1, cause unknown).
/// Signals go only to a live process that still looks like the engine (never to a recycled pid).
public final class AdoptedServer: ServerHandle, @unchecked Sendable {
    public let info: ServerLockInfo
    public let lockURL: URL
    public let events: AsyncStream<ServerEvent>
    public var isAdopted: Bool { true }

    private let inspector: any ProcessInspector
    private let pollInterval: TimeInterval
    private let continuation: AsyncStream<ServerEvent>.Continuation
    private let lock = NSLock()
    private var exitInfo: ServerExit?
    private var waiters: [CheckedContinuation<ServerExit, Never>] = []
    private var started = false
    private var sentTerm = false
    private var sentKill = false
    private var watcher: Task<Void, Never>?

    public init(info: ServerLockInfo, lockURL: URL = ServerLock.defaultURL,
                inspector: any ProcessInspector = SystemProcessInspector(), pollInterval: TimeInterval = 0.25) {
        self.info = info
        self.lockURL = lockURL
        self.inspector = inspector
        self.pollInterval = pollInterval
        (events, continuation) = AsyncStream.makeStream(of: ServerEvent.self, bufferingPolicy: .unbounded)
    }

    deinit { watcher?.cancel() }

    public var pid: Int32? { info.pid }
    public var isRunning: Bool { lock.withLock { started && exitInfo == nil } }
    public var exit: ServerExit? { lock.withLock { exitInfo } }

    /// Emits `.spawned` / `.listening` (what the state machine expects from a child) and starts watching the pid.
    public func start() {
        let first: Bool = lock.withLock {
            defer { started = true }
            return !started
        }
        guard first else { return }
        continuation.yield(.spawned(pid: info.pid))
        continuation.yield(.listening(host: info.host, port: info.port, pid: info.pid))
        let interval = pollInterval
        watcher = Task.detached { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                if !self.processIsTheServer() {
                    self.finalize()
                    return
                }
                try? await Task.sleep(nanoseconds: UInt64(interval * 1e9))
            }
        }
    }

    private func processIsTheServer() -> Bool {
        let f = inspector.facts(pid: info.pid)
        return f.alive && f.looksLikeEngine != false
    }

    private func finalize() {
        let (e, ws): (ServerExit?, [CheckedContinuation<ServerExit, Never>]) = lock.withLock {
            guard exitInfo == nil else { return (nil, []) }
            let x: ServerExit
            if sentKill {
                x = ServerExit(status: SIGKILL, uncaughtSignal: true, summary: nil)
            } else if sentTerm || lockReleased() {
                x = ServerExit(status: 0, uncaughtSignal: false, summary: nil)
            } else {
                x = ServerExit(status: 1, uncaughtSignal: false, summary: ServerSummary(
                    status: "error", cmd: "serve", exitCode: nil,
                    error: "the adopted server (pid \(info.pid)) exited unexpectedly; its exit status is unknown (server.lock was left behind)"))
            }
            exitInfo = x
            let w = waiters
            waiters = []
            return (x, w)
        }
        guard let x = e else { return }
        continuation.yield(.exited(x))
        continuation.finish()
        for w in ws { w.resume(returning: x) }
    }

    /// The server removed its lock (clean exit), or the file now belongs to another server.
    private func lockReleased() -> Bool {
        guard let d = FileManager.default.contents(atPath: lockURL.path) else { return true }
        guard let now = try? ServerLockInfo.parse(d) else { return false }
        return now.pid != info.pid
    }

    @discardableResult
    public func signal(_ sig: Int32) -> Bool {
        lock.withLock {
            guard exitInfo == nil else { return false }
            let f = inspector.facts(pid: info.pid)
            guard f.alive, f.looksLikeEngine != false else { return false }
            guard Darwin.kill(info.pid, sig) == 0 else { return false }
            if sig == SIGKILL { sentKill = true } else if sig == SIGTERM || sig == SIGINT { sentTerm = true }
            return true
        }
    }

    public func waitForExit() async -> ServerExit {
        await withCheckedContinuation { (c: CheckedContinuation<ServerExit, Never>) in
            let ready: ServerExit? = lock.withLock {
                if let e = exitInfo { return e }
                waiters.append(c)
                return nil
            }
            if let e = ready { c.resume(returning: e) }
        }
    }

    /// SIGTERM (the server cancels the active generation, saves the snapshot, exits 0), SIGKILL after `grace`.
    public func terminate(grace: TimeInterval = 10) async -> ServerExit {
        if let e = exit { return e }
        if !lock.withLock({ started }) { start() }
        signal(SIGTERM)
        let killer = Task.detached { [weak self] in
            try? await Task.sleep(nanoseconds: UInt64(grace * 1e9))
            if !Task.isCancelled { self?.signal(SIGKILL) }
        }
        let e = await waitForExit()
        killer.cancel()
        return e
    }
}

// MARK: - "Stop it" without adopting

public enum OrphanStopper {
    /// SIGTERM to a live engine pid (unless `signalFirst` is false: a `POST /admin/shutdown` already asked it to
    /// stop, and a second signal would make it exit without saving the snapshot), wait up to `grace` for it to go,
    /// then SIGKILL; returns true when the process is gone (also when it already was). Refuses (false) a live pid
    /// that no longer looks like the engine (recycled).
    public static func stop(pid: Int32, inspector: any ProcessInspector = SystemProcessInspector(), signalFirst: Bool = true,
                            grace: TimeInterval = 10, poll: TimeInterval = 0.1) async -> Bool {
        func isServer() -> Bool {
            let f = inspector.facts(pid: pid)
            return f.alive && f.looksLikeEngine != false
        }
        let f0 = inspector.facts(pid: pid)
        if !f0.alive { return true }
        if f0.looksLikeEngine == false { return false }
        if signalFirst, Darwin.kill(pid, SIGTERM) != 0 { return !isServer() }
        let t0 = Date()
        while Date().timeIntervalSince(t0) < grace {
            if !isServer() { return true }
            try? await Task.sleep(nanoseconds: UInt64(poll * 1e9))
        }
        if isServer() { _ = Darwin.kill(pid, SIGKILL) }
        for _ in 0..<50 {
            if !isServer() { return true }
            try? await Task.sleep(nanoseconds: UInt64(poll * 1e9))
        }
        return !isServer()
    }
}
