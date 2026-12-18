import Dispatch
import Foundation

// Auto-idle on the GUI side (design §3): the countdown the server schedules (`/admin/status.idle.unload_at`,
// P4 contract: unix seconds), the autoload policy, the menu-bar status line, early unload under memory
// pressure, and the dev real-run lock line. All pure, so the tests pin the exact texts and decisions.

// MARK: - idle countdown

public enum IdleDisplay {
    /// A scheduled unload this far in the past is stale (the server should have unloaded and said so); hide it.
    public static let staleAfter: TimeInterval = 5

    /// Seconds until the server's idle unload; nil = show nothing (no timer, model not idle-ready, stale value).
    public static func remaining(unloadAt: Date?, phase: ServerPhase, now: Date) -> TimeInterval? {
        guard phase == .ready, let at = unloadAt else { return nil }
        let r = at.timeIntervalSince(now)
        if r < -staleAfter { return nil }
        return max(0, r)
    }

    /// "loads on next request" / "manual load" (design §3 `idle.autoload`).
    public static func autoloadLabel(_ autoload: Bool) -> String { autoload ? "loads on next request" : "manual load" }

    /// The autoload policy in force: the server's own value when it reports one (P4), else the config's.
    public static func autoload(status: AdminStatus.Idle?, config: Bool) -> Bool { status?.autoload ?? config }

    /// The Dashboard "Idle unload" row. nil while there is no status (server stopped / not connected).
    public static func summary(idle: AdminStatus.Idle?, phase: ServerPhase, configMinutes: Int, autoload: Bool,
                               now: Date) -> String? {
        guard let idle else { return nil }
        guard idle.timerImplemented else { return "not run by this server build (idle.timer \"\(idle.timer ?? "absent")\")" }
        let minutes = idle.minutes ?? configMinutes
        let policy = autoloadLabel(autoload)
        if minutes == 0 { return "off (never unloads when idle) · \(policy)" }
        switch phase {
        case .ready:
            if let r = remaining(unloadAt: idle.unloadAt, phase: phase, now: now) {
                return "unloads in \(Format.countdown(r)) (after \(minutes) min idle) · \(policy)"
            }
            return "after \(minutes) min idle · \(policy)"
        case .busy:
            return "paused while a request runs; \(minutes) min after the last one · \(policy)"
        case .unloaded:
            return "model unloaded · \(policy)"
        default:
            return "after \(minutes) min idle · \(policy)"
        }
    }
}

// MARK: - the status line (menu bar + Dashboard)

/// Why the GUI itself unloaded the model (the server only knows `manual`).
public enum UnloadCause: String, Sendable, Equatable {
    case memoryPressure = "memory pressure"
}

public enum StatusText {
    /// "Ready · unloads in 12:40", "Idle — model unloaded after idle (manual load)", "Port 6366 is in use — held by …".
    public static func line(phase: ServerPhase, idle: AdminStatus.Idle?, autoload: Bool, unloadCause: UnloadCause? = nil,
                            portOwner: String? = nil, now: Date) -> String {
        if case .unloaded = phase, let c = unloadCause {
            return "Idle — model unloaded under \(c.rawValue) (\(IdleDisplay.autoloadLabel(autoload)))"
        }
        var s = phase.statusLine(autoload: autoload)
        if let r = IdleDisplay.remaining(unloadAt: idle?.unloadAt, phase: phase, now: now) {
            s += " · unloads in \(Format.countdown(r))"
        }
        if case .error(let f) = phase, f.kind == .portBusy, let o = portOwner {
            s += " — held by \(o)"
        }
        return s
    }
}

// MARK: - memory pressure

public enum MemoryPressureLevel: Int, Sendable, Comparable, CustomStringConvertible {
    case normal = 0, warning = 1, critical = 2

    /// The highest level in a dispatch memory-pressure event mask.
    public init(_ e: DispatchSource.MemoryPressureEvent) {
        if e.contains(.critical) {
            self = .critical
        } else if e.contains(.warning) {
            self = .warning
        } else {
            self = .normal
        }
    }

    public static func < (a: Self, b: Self) -> Bool { a.rawValue < b.rawValue }
    public var description: String { ["normal", "warning", "critical"][rawValue] }
}

public enum MemoryPressureAction: Sendable, Equatable {
    case unload
    /// Not now (a request is running or queued): check again when the server is back to `ready`. The kernel only
    /// sends another event when the level changes, so a critical level that outlasts a generation needs this.
    case later(String)
    case ignore(String)
}

/// Design §3 "Memory pressure": when `idle.on_memory_pressure` is on and the system reports pressure at or above
/// the threshold (critical), unload a loaded **idle** model early — never mid-generation, never with requests
/// queued — and not again within the cooldown. The server refuses an unload with 409 if a request slipped in.
public enum MemoryPressurePolicy {
    public static let defaultCooldown: TimeInterval = 60

    public static func decide(level: MemoryPressureLevel, threshold: MemoryPressureLevel = .critical, enabled: Bool,
                              phase: ServerPhase, processAlive: Bool, status: AdminStatus?, lastUnloadRequest: Date?,
                              now: Date, cooldown: TimeInterval = defaultCooldown) -> MemoryPressureAction {
        guard enabled else { return .ignore("idle.on_memory_pressure is off") }
        guard level >= threshold else { return .ignore("pressure \(level) is below \(threshold)") }
        guard processAlive else { return .ignore("no server") }
        switch phase {
        case .ready: break
        case .busy: return .later("a generation is running")
        default: return .ignore("the model is not loaded and idle (\(phase.name))")
        }
        if status?.request != nil { return .later("a request is active") }
        if let q = status?.queue, q.depth > 0 { return .later("\(q.depth) request(s) queued") }
        if let t = lastUnloadRequest, now.timeIntervalSince(t) < cooldown {
            return .ignore("an unload was requested \(Int(now.timeIntervalSince(t))) s ago")
        }
        return .unload
    }
}

// MARK: - dev real-run lock

public enum DevLockDisplay {
    /// The convention of tools/realrun_lock.sh.
    public static var defaultPath: String {
        FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("nemo-engine/.realrun.lockdir").path
    }

    /// The holder line of a lockdir (`<lockdir>/owner`: "HH:MM:SS pid=N cmd"), "unknown holder" when the
    /// directory exists without it, nil when there is no lock.
    public static func diskOwner(path: String, fileManager: FileManager = .default) -> String? {
        var isDir: ObjCBool = false
        guard fileManager.fileExists(atPath: path, isDirectory: &isDir), isDir.boolValue else { return nil }
        guard let d = fileManager.contents(atPath: (path as NSString).appendingPathComponent("owner")) else { return "unknown holder" }
        let s = String(decoding: d.prefix(200), as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        return s.isEmpty ? "unknown holder" : s
    }

    /// The Dashboard / Advanced line; nil when the server does not report `dev_lock` (P1–P3: show nothing).
    public static func describe(_ d: AdminStatus.DevLock?, respect: Bool, diskOwner: String?) -> String? {
        guard let d else { return nil }
        let at = d.path.map { " (\(($0 as NSString).abbreviatingWithTildeInPath))" } ?? ""
        if d.held == true { return "held by this server while the model is loaded\(at)" }
        if let o = d.owner ?? diskOwner { return "held by another process (dev bench): \(o)\(at)" }
        if !respect { return "not used (Respect the dev lock is off)\(at)" }
        return "free; taken while a model is loaded\(at)"
    }
}
