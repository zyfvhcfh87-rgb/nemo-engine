import Foundation

// The GUI state machine of design §1. Single source while the server runs:
// `/admin/status.state` (plus `/admin/events` state frames and the stdout lifecycle lines);
// `stopped` / `starting` / `error(exit)` are derived from the process.

public struct BusyInfo: Sendable, Equatable {
    public var requestID: String?
    public var phase: String          // queued | prefill | generating
    public var queued: Int
    public var promptTokens: Int
    public var prefillPos: Int
    public var cachedTokens: Int
    public var generated: Int
    public var tokS: Double

    public init(requestID: String? = nil, phase: String = "generating", queued: Int = 0, promptTokens: Int = 0,
                prefillPos: Int = 0, cachedTokens: Int = 0, generated: Int = 0, tokS: Double = 0) {
        self.requestID = requestID
        self.phase = phase
        self.queued = queued
        self.promptTokens = promptTokens
        self.prefillPos = prefillPos
        self.cachedTokens = cachedTokens
        self.generated = generated
        self.tokS = tokS
    }

    /// "queued 1" / "prefill 3 200/20 480 tok" / "generating 412 tok · 74 tok/s"
    public var line: String {
        switch phase {
        case "queued": return "queued \(max(queued, 1))"
        case "prefill": return "prefill \(prefillPos.formatted())/\(promptTokens.formatted()) tok"
        default: return "generating \(generated.formatted()) tok · \(String(format: "%.0f", tokS)) tok/s"
        }
    }
}

public enum FaultKind: String, Sendable, Equatable {
    case portBusy, weightsMissing, loadFailed, crash, exited, spawnFailed, invalidConfig, engineMissing
}

/// The one primary fix each error state offers (design §6).
public enum FaultFix: String, Sendable, Equatable {
    case useNextFreePort = "Use next free port"
    case chooseWeights = "Choose weights folder…"
    case retry = "Retry"
    case restart = "Restart"
    case showLog = "Show log"
    case openSettings = "Fix settings…"
    case chooseEngine = "Choose engine…"
}

public struct ServerFault: Sendable, Equatable {
    public var kind: FaultKind
    public var message: String
    public var fix: FaultFix
    public init(kind: FaultKind, message: String, fix: FaultFix) {
        self.kind = kind
        self.message = message
        self.fix = fix
    }
}

public enum ServerPhase: Sendable, Equatable {
    case stopped
    case starting
    case unloaded(reason: String?)    // startup | idle | manual
    case loading(phase: String?)      // last load_phase mark
    case ready
    case busy(BusyInfo)
    case unloading
    case stopping
    case error(ServerFault)

    public var name: String {
        switch self {
        case .stopped: return "stopped"
        case .starting: return "starting"
        case .unloaded: return "unloaded"
        case .loading: return "loading"
        case .ready: return "ready"
        case .busy: return "busy"
        case .unloading: return "unloading"
        case .stopping: return "stopping"
        case .error: return "error"
        }
    }

    /// Not stopped and not an error state. Whether a server *process* exists is
    /// `ServerMachine.processAlive` (a failed load leaves the process listening in `error`).
    public var isRunning: Bool {
        switch self {
        case .stopped, .error: return false
        default: return true
        }
    }

    public var isModelLoaded: Bool {
        switch self {
        case .ready, .busy: return true
        default: return false
        }
    }

    public var isUnloadedOrUnloading: Bool {
        switch self {
        case .unloaded, .unloading: return true
        default: return false
        }
    }

    /// Menu-bar status line (design §1 table), with `idle.autoload` on.
    public var statusLine: String { statusLine(autoload: true) }

    /// Menu-bar status line; `autoload` picks "(loads on next request)" or "(manual load)" while unloaded.
    public func statusLine(autoload: Bool) -> String {
        switch self {
        case .stopped: return "Server stopped"
        case .starting: return "Starting…"
        case .unloaded(let r):
            // "pressure": the server's own memory-pressure unload (perf2-pressure-guard), worded like the GUI's
            let why = r == "idle" ? " after idle" : r == "pressure" ? " under memory pressure" : ""
            return "Idle — model unloaded\(why) (\(IdleDisplay.autoloadLabel(autoload)))"
        case .loading(let p): return p.map { "Loading: \(LoadPhases.label($0))" } ?? "Loading…"
        case .ready: return "Ready"
        case .busy(let b): return b.line
        case .unloading: return "Unloading…"
        case .stopping: return "Stopping…"
        case .error(let f): return f.message
        }
    }

    /// SF Symbol per state: the shape differs in every state, so the state is never colour alone.
    public var symbol: String {
        switch self {
        case .stopped: return "circle"
        case .starting: return "circle.dotted"
        case .unloaded: return "circle.lefthalf.filled"
        case .loading: return "circle.dashed"
        case .ready: return "circle.fill"
        case .busy: return "bolt.circle.fill"
        case .unloading, .stopping: return "circle.dotted"
        case .error: return "exclamationmark.triangle.fill"
        }
    }

    /// VoiceOver label for the menu-bar glyph.
    public var accessibilityLabel: String { "NemoEngine: \(statusLine)" }
}

/// Human names for the engine's load marks (REPORT-startup.md; pushed as `load_phase` events).
public enum LoadPhases {
    static let names: [String: String] = [
        "ws_open": "open weights", "manifest_hash": "hash manifest", "schedule_alloc": "allocate schedule",
        "bind_weights": "bind weights", "caches": "allocate caches", "dense_warm_join": "warm dense",
        "budget_clamp": "size arena", "arena_alloc": "allocate arena", "arena_restore_block": "restore arena",
        "restore_wait": "restore arena", "backend_create": "compile kernels", "register_regions": "register memory",
        "register_dense": "register dense", "make_resident": "make resident", "tokenizer": "tokenizer",
        "dense_quant": "quantize dense", "lm_head_quantize": "quantize lm head",
    ]
    public static func label(_ phase: String) -> String { names[phase] ?? phase.replacingOccurrences(of: "_", with: " ") }
}

public struct ListenAddress: Sendable, Equatable {
    public let host: String
    public let port: Int
}

public enum MachineEvent: Sendable, Equatable {
    case startRequested
    case spawnFailed(String)
    case engineMissing(String)
    case invalidConfig(String)
    case process(ServerEvent)
    case status(AdminStatus)
    case adminEvent(AdminEvent)
    case stopRequested
    case dismissError
}

/// Pure reducer: (phase, event) → phase. AppModel feeds it every input; tests drive it directly.
public struct ServerMachine: Sendable, Equatable {
    public private(set) var phase: ServerPhase = .stopped
    /// Set by stopRequested: an exit that follows is a normal stop, not an error.
    public private(set) var stopping = false
    /// A `nemo serve` child exists (spawned, not yet exited) — also in `error` after a failed load,
    /// where the server keeps listening and `POST /admin/load` retries.
    public private(set) var processAlive = false
    public private(set) var listen: ListenAddress? = nil
    public private(set) var lastLoadError: String?

    public init() {}

    public mutating func apply(_ e: MachineEvent) {
        switch e {
        case .startRequested:
            stopping = false
            listen = nil
            lastLoadError = nil
            phase = .starting
        case .spawnFailed(let m):
            processAlive = false
            phase = .error(ServerFault(kind: .spawnFailed, message: m, fix: .showLog))
        case .engineMissing(let m):
            phase = .error(ServerFault(kind: .engineMissing, message: m, fix: .chooseEngine))
        case .invalidConfig(let m):
            phase = .error(ServerFault(kind: .invalidConfig, message: m, fix: .openSettings))
        case .stopRequested:
            stopping = true
            if processAlive || phase.isRunning { phase = .stopping }
        case .dismissError:
            // a live server in error (failed load) stays in error until a load or stop
            if case .error = phase, !processAlive { phase = .stopped }
        case .process(let pe):
            applyProcess(pe)
        case .status(let s):
            guard processAlive, !stopping else { return }
            if let err = s.model?.error, !err.isEmpty { lastLoadError = err }
            applyServerState(s.state, reason: s.reason, busy: s.request.map { busyInfo($0, queue: s.queue?.depth ?? 0) })
        case .adminEvent(let ev):
            guard processAlive, !stopping else { return }
            if let st = ev.state {
                applyServerState(st, reason: ev.data["reason"]?.stringValue, busy: nil)
            } else if let lp = ev.loadPhase, case .loading = phase {
                phase = .loading(phase: lp.phase)
            } else if ev.type == "request_progress", case .busy(var b) = phase {
                b.requestID = ev.data["id"]?.stringValue ?? b.requestID
                b.phase = ev.data["phase"]?.stringValue ?? b.phase
                b.promptTokens = Int(ev.data["prompt_tokens"]?.intValue ?? Int64(b.promptTokens))
                b.prefillPos = Int(ev.data["prefill_pos"]?.intValue ?? Int64(b.prefillPos))
                b.cachedTokens = Int(ev.data["cached_tokens"]?.intValue ?? Int64(b.cachedTokens))
                b.generated = Int(ev.data["generated"]?.intValue ?? Int64(b.generated))
                b.tokS = ev.data["tok_s"]?.doubleValue ?? b.tokS
                phase = .busy(b)
            } else if ev.type == "warn", let m = ev.data["message"]?.stringValue, m.hasPrefix("load failed") {
                lastLoadError = m
            }
        }
    }

    private func busyInfo(_ r: AdminStatus.Request, queue: Int) -> BusyInfo {
        BusyInfo(requestID: r.id, phase: r.phase, queued: queue, promptTokens: r.promptTokens ?? 0, prefillPos: r.prefillPos ?? 0,
                 cachedTokens: r.cachedTokens ?? 0, generated: r.generated ?? 0, tokS: r.tokS ?? 0)
    }

    private mutating func applyServerState(_ s: String, reason: String?, busy: BusyInfo?) {
        switch s {
        case "unloaded": phase = .unloaded(reason: reason)
        case "loading":
            if case .loading = phase { return }   // keep the last phase mark
            phase = .loading(phase: nil)
        case "ready": phase = .ready
        case "busy":
            if let b = busy { phase = .busy(b) } else if case .busy = phase {} else { phase = .busy(BusyInfo()) }
        case "unloading": phase = .unloading
        case "stopping": phase = .stopping
        case "error":
            let m = lastLoadError.map { $0.hasPrefix("load failed") ? $0 : "load failed: " + $0 } ?? "load failed"
            let weights = m.contains("No such file") || m.contains("cannot open") || m.contains("weights")
            phase = .error(ServerFault(kind: weights ? .weightsMissing : .loadFailed, message: m,
                                       fix: weights ? .chooseWeights : .retry))
        default: break
        }
    }

    private mutating func applyProcess(_ e: ServerEvent) {
        switch e {
        case .spawned:
            processAlive = true
            if !stopping { phase = .starting }
        case .listening(let h, let p, _):
            listen = ListenAddress(host: h, port: p)
        case .state(let s):
            guard !stopping else { return }
            applyServerState(s, reason: s == "unloaded" ? (phase == .starting ? "startup" : nil) : nil, busy: nil)
        case .stdout, .stderr:
            break
        case .exited(let x):
            processAlive = false
            if stopping && (x.kind == .ok || x.kind == .interrupted || x.uncaughtSignal) {
                phase = .stopped
            } else if x.kind == .ok {
                phase = .stopped   // POST /admin/shutdown from elsewhere: a normal stop
            } else {
                phase = .error(Self.fault(for: x, port: listen?.port))
            }
            stopping = false
        }
    }

    /// Exit → error state with its cause and one primary fix.
    public static func fault(for x: ServerExit, port: Int?) -> ServerFault {
        let msg = x.reason
        switch x.kind {
        case .portInUse:
            return ServerFault(kind: .portBusy, message: port.map { "Port \($0) is in use" } ?? "Port in use — \(msg)",
                               fix: .useNextFreePort)
        case .crash:
            return ServerFault(kind: .crash, message: msg, fix: .restart)
        case .usage:
            return ServerFault(kind: .invalidConfig, message: msg, fix: .openSettings)
        default:
            let lower = msg.lowercased()
            if lower.contains("tokenizer") || lower.contains("weights") || lower.contains("no such file")
                || lower.contains("cannot open")
            {
                return ServerFault(kind: .weightsMissing, message: msg, fix: .chooseWeights)
            }
            return ServerFault(kind: .exited, message: msg, fix: .showLog)
        }
    }
}
