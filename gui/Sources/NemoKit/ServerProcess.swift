import Darwin
import Foundation

// Supervision of `nemo serve` (design §2 "Supervision (GUI side)", §6 "Process management"):
// spawn with an argument array (no shell), parse the lifecycle JSON lines on stdout
// ({"ev":"listening",…}, {"ev":"state","state":…}, and the summary JSON as the last line), pipe
// stderr into the log store, terminate SIGTERM → 10 s → SIGKILL.

// MARK: - lifecycle lines

public struct ServerSummary: Sendable, Equatable {
    public let status: String          // ok | error | usage_error | crash
    public let cmd: String?
    public let exitCode: Int?
    public let error: String?
    public let signal: Int?
    public let phase: String?
    public let raw: JSONValue

    public init(status: String, cmd: String? = "serve", exitCode: Int?, error: String?, signal: Int? = nil, phase: String? = nil,
                raw: JSONValue = .null) {
        self.status = status
        self.cmd = cmd
        self.exitCode = exitCode
        self.error = error
        self.signal = signal
        self.phase = phase
        self.raw = raw
    }
}

public enum LifecycleLine: Sendable, Equatable {
    case listening(host: String, port: Int, pid: Int32)
    case state(String)
    case summary(ServerSummary)
    case other(String)

    /// One stdout line of `nemo serve`. The summary is recognised by its `status` + `exit_code`
    /// keys (normal summaries and the crash record alike).
    public static func parse(_ line: String) -> LifecycleLine {
        let t = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard t.hasPrefix("{"), let v = try? JSONValue.parse(t), let o = v.objectValue else { return .other(line) }
        if let ev = o["ev"]?.stringValue {
            if ev == "listening", let port = o["port"]?.intValue {
                return .listening(host: o["host"]?.stringValue ?? "127.0.0.1", port: Int(port), pid: Int32(o["pid"]?.intValue ?? 0))
            }
            if ev == "state", let s = o["state"]?.stringValue { return .state(s) }
            return .other(line)
        }
        if let st = o["status"]?.stringValue, o["exit_code"] != nil {
            return .summary(ServerSummary(
                status: st, cmd: o["cmd"]?.stringValue, exitCode: o["exit_code"]?.intValue.map { Int($0) },
                error: o["error"]?.stringValue, signal: o["signal"]?.intValue.map { Int($0) },
                phase: o["phase"]?.stringValue, raw: v))
        }
        return .other(line)
    }
}

/// Splits a byte stream into lines (LF or CRLF); invalid UTF-8 is replaced, never dropped.
public struct LineSplitter: Sendable {
    private var buf = Data()
    public init() {}

    public mutating func feed(_ data: Data) -> [String] {
        buf.append(data)
        var lines: [String] = []
        while let nl = buf.firstIndex(of: 0x0A) {
            var line = buf[buf.startIndex..<nl]
            if line.last == 0x0D { line = line.dropLast() }
            lines.append(String(decoding: line, as: UTF8.self))
            buf.removeSubrange(buf.startIndex...nl)
        }
        return lines
    }

    /// The unterminated tail at EOF.
    public mutating func finish() -> [String] {
        defer { buf.removeAll() }
        if buf.isEmpty { return [] }
        var line = buf[...]
        if line.last == 0x0D { line = line.dropLast() }
        return [String(decoding: line, as: UTF8.self)]
    }
}

// MARK: - exit

public enum ExitKind: Sendable, Equatable {
    case ok                    // 0: graceful stop (SIGTERM / SIGINT / POST /admin/shutdown)
    case error                 // 1
    case usage                 // 2
    case portInUse             // 3
    case interrupted           // 130: second signal during the stop
    case crash(signal: Int32)  // 128+N (crash record) or killed by an uncaught signal
}

public struct ServerExit: Sendable, Equatable, CustomStringConvertible {
    /// Exit status, or the signal number when `uncaughtSignal`.
    public let status: Int32
    public let uncaughtSignal: Bool
    public let summary: ServerSummary?

    public init(status: Int32, uncaughtSignal: Bool, summary: ServerSummary?) {
        self.status = status
        self.uncaughtSignal = uncaughtSignal
        self.summary = summary
    }

    public var kind: ExitKind {
        if uncaughtSignal { return .crash(signal: status) }
        switch status {
        case 0: return .ok
        case 1: return .error
        case 2: return .usage
        case 3: return .portInUse
        case 130: return .interrupted
        case 129...191: return .crash(signal: status - 128)
        default: return .error
        }
    }

    /// The message for the error state: the summary's error, else the code / signal.
    public var reason: String {
        if let e = summary?.error, !e.isEmpty { return e }
        switch kind {
        case .ok: return "stopped"
        case .portInUse: return "port in use"
        case .usage: return "invalid arguments (exit 2)"
        case .interrupted: return "interrupted during shutdown (exit 130)"
        case .crash(let s):
            let name = String(cString: strsignal(s))
            if let ph = summary?.phase { return "crashed: \(name) (signal \(s)) in \(ph)" }
            return "crashed: \(name) (signal \(s))"
        case .error: return "exited with code \(status)"
        }
    }

    public var description: String {
        uncaughtSignal ? "signal \(status)" : "exit \(status)"
    }
}

// MARK: - process

public enum ServerEvent: Sendable, Equatable {
    case spawned(pid: Int32)
    case listening(host: String, port: Int, pid: Int32)
    case state(String)
    case stdout(String)   // stdout lines that are not lifecycle lines
    case stderr(String)
    case exited(ServerExit)
}

public struct ServerProcessError: Error, CustomStringConvertible, Sendable {
    public let message: String
    public var description: String { message }
}

/// One `nemo serve` child. Events arrive on `events` in stdout order (stderr interleaves); the
/// final `.exited` comes after both pipes reached EOF, so the summary line is always parsed first.
public final class ServerProcess: @unchecked Sendable {
    public let executable: URL
    public let arguments: [String]
    public let environment: [String: String]
    public let events: AsyncStream<ServerEvent>

    private let lock = NSLock()
    private let continuation: AsyncStream<ServerEvent>.Continuation
    private var process: Process?
    private var outSplit = LineSplitter()
    private var errSplit = LineSplitter()
    private var lastSummary: ServerSummary?
    private var exitInfo: ServerExit?
    private var waiters: [CheckedContinuation<ServerExit, Never>] = []
    private var pending = 0           // stdout EOF + stderr EOF + termination
    private var termination: (Int32, Bool)?

    public init(executable: URL, arguments: [String], environment: [String: String]) {
        self.executable = executable
        self.arguments = arguments
        self.environment = environment
        (events, continuation) = AsyncStream.makeStream(of: ServerEvent.self, bufferingPolicy: .unbounded)
    }

    public var pid: Int32? { lock.withLock { process.map { $0.processIdentifier } } }
    public var isRunning: Bool { lock.withLock { process != nil && exitInfo == nil } }
    public var exit: ServerExit? { lock.withLock { exitInfo } }

    public func start() throws {
        let p = Process()
        p.executableURL = executable
        p.arguments = arguments
        p.environment = environment
        p.standardInput = FileHandle.nullDevice
        let out = Pipe(), err = Pipe()
        p.standardOutput = out
        p.standardError = err
        lock.withLock { pending = 3 }
        out.fileHandleForReading.readabilityHandler = { [weak self] h in self?.read(h, stdout: true) }
        err.fileHandleForReading.readabilityHandler = { [weak self] h in self?.read(h, stdout: false) }
        p.terminationHandler = { [weak self] pr in
            self?.terminated(status: pr.terminationStatus, signal: pr.terminationReason == .uncaughtSignal)
        }
        do {
            try p.run()
        } catch {
            out.fileHandleForReading.readabilityHandler = nil
            err.fileHandleForReading.readabilityHandler = nil
            throw ServerProcessError(message: "cannot start \(executable.path): \(error.localizedDescription)")
        }
        lock.withLock { process = p }
        continuation.yield(.spawned(pid: p.processIdentifier))
    }

    private func read(_ h: FileHandle, stdout: Bool) {
        let d = h.availableData
        var lines: [String]
        if d.isEmpty {
            h.readabilityHandler = nil
            lines = lock.withLock { stdout ? outSplit.finish() : errSplit.finish() }
        } else {
            lines = lock.withLock { stdout ? outSplit.feed(d) : errSplit.feed(d) }
        }
        for l in lines {
            if stdout {
                switch LifecycleLine.parse(l) {
                case .listening(let host, let port, let pid): continuation.yield(.listening(host: host, port: port, pid: pid))
                case .state(let s): continuation.yield(.state(s))
                case .summary(let s):
                    lock.withLock { lastSummary = s }
                    continuation.yield(.stdout(l))
                case .other(let o): continuation.yield(.stdout(o))
                }
            } else {
                continuation.yield(.stderr(l))
            }
        }
        if d.isEmpty { arrive() }
    }

    private func terminated(status: Int32, signal: Bool) {
        lock.withLock { termination = (status, signal) }
        arrive()
        // A pipe that never reports EOF (a stray inherited fd) must not hold the exit back.
        DispatchQueue.global().asyncAfter(deadline: .now() + 2) { [weak self] in self?.finalize() }
    }

    private func arrive() {
        let done: Bool = lock.withLock {
            pending -= 1
            return pending <= 0
        }
        if done { finalize() }
    }

    private func finalize() {
        let (info, ws): (ServerExit?, [CheckedContinuation<ServerExit, Never>]) = lock.withLock {
            guard exitInfo == nil, let t = termination else { return (nil, []) }
            let e = ServerExit(status: t.0, uncaughtSignal: t.1, summary: lastSummary)
            exitInfo = e
            let w = waiters
            waiters = []
            return (e, w)
        }
        guard let e = info else { return }
        continuation.yield(.exited(e))
        continuation.finish()
        for w in ws { w.resume(returning: e) }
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

    /// Sends `sig` unless the child already exited (never signals a recycled pid).
    @discardableResult
    public func signal(_ sig: Int32) -> Bool {
        lock.withLock {
            guard let p = process, exitInfo == nil, termination == nil else { return false }
            return Darwin.kill(p.processIdentifier, sig) == 0
        }
    }

    /// Graceful stop: SIGTERM (the server cancels the in-flight generation, saves the warm-start
    /// snapshot, exits 0), then SIGKILL after `grace` seconds.
    public func terminate(grace: TimeInterval = 10) async -> ServerExit {
        if lock.withLock({ process == nil }) {
            return ServerExit(status: 0, uncaughtSignal: false, summary: nil)
        }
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

// MARK: - engine binary

public struct ResolvedEngine: Sendable, Equatable {
    public enum Source: String, Sendable { case advanced, bundle, environment }
    public let url: URL
    public let source: Source
    /// `--kernels-dir` for this engine: the bundle's Resources (holds kernels/**.metal) when the
    /// engine is the bundled helper; nil = the engine's compiled-in source root.
    public let kernelsDir: String?
}

public enum EngineLocator {
    /// Advanced `engine_path`, else the bundle's `Contents/Helpers/nemo`, else env NEMO_ENGINE_BIN.
    /// An explicitly configured path that is missing resolves to nil (no silent fallback).
    public static func resolve(enginePath: String, bundleURL: URL?, environment: [String: String],
                               isExecutable: (String) -> Bool = { FileManager.default.isExecutableFile(atPath: $0) },
                               isDirectory: (String) -> Bool = { p in
                                   var d: ObjCBool = false
                                   return FileManager.default.fileExists(atPath: p, isDirectory: &d) && d.boolValue
                               }) -> ResolvedEngine? {
        if !enginePath.isEmpty {
            let p = expandTilde(enginePath)
            return isExecutable(p) ? ResolvedEngine(url: URL(fileURLWithPath: p), source: .advanced, kernelsDir: nil) : nil
        }
        if let b = bundleURL {
            let helper = b.appendingPathComponent("Contents/Helpers/nemo").path
            if isExecutable(helper) {
                let res = b.appendingPathComponent("Contents/Resources").path
                let k = isDirectory(res + "/kernels") ? res : nil
                return ResolvedEngine(url: URL(fileURLWithPath: helper), source: .bundle, kernelsDir: k)
            }
        }
        if let e = environment["NEMO_ENGINE_BIN"], !e.isEmpty, isExecutable(e) {
            return ResolvedEngine(url: URL(fileURLWithPath: e), source: .environment, kernelsDir: nil)
        }
        return nil
    }
}

// MARK: - orphan adoption seam (P4)

/// A server left running by a previous app instance. Design §6: on launch, an orphaned server
/// holding `~/Library/Application Support/NemoEngine/server.lock` is adopted (its port is read from
/// the lock file) or stopped. The server-side `flock` lands in P4; until then the finder reports
/// nothing and the app always spawns its own child.
public struct OrphanServer: Sendable, Equatable {
    public let pid: Int32
    public let host: String
    public let port: Int
}

public protocol OrphanFinder: Sendable {
    func findOrphan() -> OrphanServer?
}

public struct ServerLock: OrphanFinder {
    public static var path: URL { ConfigStore.supportDir.appendingPathComponent("server.lock") }
    public init() {}
    /// P3: always nil (no server writes the lock yet).
    public func findOrphan() -> OrphanServer? { nil }
}

// MARK: - log files

/// `~/Library/Logs/NemoEngine/engine-YYYYMMDD-HHMMSS.jsonl` (one per server start: the engine
/// opens its log with "w", so a per-day name would erase earlier runs of the same day).
public enum LogFiles {
    public static var directory: URL {
        FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Logs/NemoEngine", isDirectory: true)
    }

    public static func name(for date: Date) -> String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.timeZone = .current
        f.dateFormat = "yyyyMMdd-HHmmss"
        return "engine-\(f.string(from: date)).jsonl"
    }

    public static func newLogURL(in dir: URL = directory, date: Date = Date()) throws -> URL {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.appendingPathComponent(name(for: date))
    }

    /// Deletes engine-*.jsonl older than `days` (by modification date). Returns the deleted names.
    @discardableResult
    public static func prune(in dir: URL = directory, retentionDays days: Int, now: Date = Date()) -> [String] {
        let fm = FileManager.default
        guard let items = try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: [.contentModificationDateKey]) else {
            return []
        }
        let cutoff = now.addingTimeInterval(-Double(max(1, days)) * 86400)
        var gone: [String] = []
        for u in items where u.lastPathComponent.hasPrefix("engine-") && u.pathExtension == "jsonl" {
            let m = (try? u.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? now
            if m < cutoff, (try? fm.removeItem(at: u)) != nil { gone.append(u.lastPathComponent) }
        }
        return gone.sorted()
    }
}
