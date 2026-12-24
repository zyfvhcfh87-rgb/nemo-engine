import Foundation

/// Inline validation before start (design §6 "Validation and errors"). The server's
/// `PUT /admin/config` stays the authority; its `errors[]` use the same dotted keys, so both map
/// onto the same fields.
public struct ValidationIssue: Sendable, Equatable, Identifiable, CustomStringConvertible {
    public enum Severity: String, Sendable { case error, warning }
    /// Dotted config key ("network.port", "model.weights_dir").
    public let key: String
    public let severity: Severity
    public let message: String
    /// The one primary fix to offer.
    public let fix: String?

    public init(key: String, severity: Severity, message: String, fix: String? = nil) {
        self.key = key
        self.severity = severity
        self.message = message
        self.fix = fix
    }
    public var id: String { key + "|" + message }
    public var description: String { "\(severity.rawValue) \(key): \(message)" }
}

public struct ValidationContext: Sendable {
    public var ramBytes: Int64
    public var home: String
    /// Is there a file (or directory) at this path? The GUI only checks presence; it never opens
    /// or parses the weight files.
    public var fileExists: @Sendable (String) -> Bool
    public var isDirectory: @Sendable (String) -> Bool
    public var isExecutable: @Sendable (String) -> Bool
    /// Trial bind; nil skips the port-in-use check (e.g. the server is already running on it).
    public var portIsFree: (@Sendable (String, Int) -> Bool)?
    /// Is an API key stored (Keychain)?
    public var apiKeyPresent: Bool

    public init(
        ramBytes: Int64 = Int64(ProcessInfo.processInfo.physicalMemory), home: String = NSHomeDirectory(),
        fileExists: @escaping @Sendable (String) -> Bool = { FileManager.default.fileExists(atPath: $0) },
        isDirectory: @escaping @Sendable (String) -> Bool = { p in
            var d: ObjCBool = false
            return FileManager.default.fileExists(atPath: p, isDirectory: &d) && d.boolValue
        },
        isExecutable: @escaping @Sendable (String) -> Bool = { FileManager.default.isExecutableFile(atPath: $0) },
        portIsFree: (@Sendable (String, Int) -> Bool)? = nil, apiKeyPresent: Bool = false
    ) {
        self.ramBytes = ramBytes
        self.home = home
        self.fileExists = fileExists
        self.isDirectory = isDirectory
        self.isExecutable = isExecutable
        self.portIsFree = portIsFree
        self.apiKeyPresent = apiKeyPresent
    }
}

public enum WeightsCheck {
    /// design §4 `model.weights_dir`: the five files the engine needs.
    public static let requiredFiles = ["dense.bin", "experts.bin", "manifest.json", "params.json", "tekken.json"]

    /// Names of the required files that are absent (presence only).
    public static func missing(in dir: String, fileExists: (String) -> Bool) -> [String] {
        requiredFiles.filter { !fileExists((dir as NSString).appendingPathComponent($0)) }
    }
}

public enum Validator {
    public static let loopbackHosts: Set<String> = ["127.0.0.1", "localhost", "::1", "[::1]"]

    public static func isLoopback(_ host: String) -> Bool { loopbackHosts.contains(host.lowercased()) }

    public static func validate(_ c: NemoConfig, context x: ValidationContext) -> [ValidationIssue] {
        var out: [ValidationIssue] = []
        func err(_ k: String, _ m: String, fix: String? = nil) { out.append(.init(key: k, severity: .error, message: m, fix: fix)) }
        func warn(_ k: String, _ m: String, fix: String? = nil) { out.append(.init(key: k, severity: .warning, message: m, fix: fix)) }
        func range<T: Comparable>(_ k: String, _ v: T, _ r: ClosedRange<T>, _ what: String) {
            if !r.contains(v) { err(k, "\(what) must be in \(r.lowerBound)–\(r.upperBound)") }
        }

        // ---- network
        let n = c.network
        if !(1024...65535).contains(n.port) {
            err("network.port", "Port must be in 1024–65535", fix: "Use 6366")
        } else if let free = x.portIsFree, !free(n.host, n.port) {
            err("network.port", "Port \(n.port) is in use by another process", fix: "Use next free port")
        }
        if n.host.trimmingCharacters(in: .whitespaces).isEmpty {
            err("network.host", "Bind address must not be empty", fix: "Use 127.0.0.1")
        } else if !isLoopback(n.host) && !(n.apiKeyEnabled && x.apiKeyPresent) {
            err("network.host", "Binding to \(n.host) (LAN) requires an API key", fix: "Turn on the API key (Advanced → Network)")
        }
        if !isLoopback(n.host) && n.host != "0.0.0.0" && !n.host.trimmingCharacters(in: .whitespaces).isEmpty {
            // the admin API only answers Host 127.0.0.1/localhost, so the GUI must reach the server on loopback
            warn("network.host", "The app supervises the server over 127.0.0.1; bind 0.0.0.0 to serve the LAN and keep the app connected",
                 fix: "Use 0.0.0.0")
        }
        if n.apiKeyEnabled && !x.apiKeyPresent {
            err("network.api_key_enabled", "The API key is on but no key is stored in the Keychain", fix: "Set an API key")
        }
        range("network.max_body_mb", n.maxBodyMB, 1...512, "Max body (MB)")
        range("network.queue_depth", n.queueDepth, 0...16, "Queue depth")
        if n.corsOrigins.count > 64 { err("network.cors_origins", "At most 64 origins") }
        if n.corsOrigins.contains(where: { $0.trimmingCharacters(in: .whitespaces).isEmpty }) {
            err("network.cors_origins", "Origins must not be empty strings")
        }

        // ---- model
        let m = c.model
        let wd = expandTilde(m.weightsDir, home: x.home)
        if m.weightsDir.isEmpty {
            err("model.weights_dir", "Choose the weights folder", fix: "Choose…")
        } else if !x.isDirectory(wd) {
            err("model.weights_dir", "Weights folder not found: \(m.weightsDir)", fix: "Choose…")
        } else {
            let miss = WeightsCheck.missing(in: wd, fileExists: x.fileExists)
            if !miss.isEmpty {
                err("model.weights_dir", "Weights folder is incomplete — missing \(miss.joined(separator: ", "))", fix: "Choose…")
            }
        }
        if !(2048...1_048_576).contains(m.ctx) {
            err("model.ctx", "Context must be in 2 048–1 048 576 tokens", fix: "Use 1M")
        }
        if case .mb(let a) = m.arenaMB, a > MemoryConstants.arenaMaxMB {
            err("model.arena_mb", "Arena must be at most 38 912 MiB (38 GiB): it is one GPU buffer and Metal's limit is 38.88 GiB",
                fix: "Use auto-max")
        } else if case .mb(let a) = m.arenaMB, !(MemoryConstants.arenaMinMB...MemoryConstants.arenaMaxMB).contains(a) {
            err("model.arena_mb", "Arena must be auto, auto-max or 8 192–38 912 MiB", fix: "Use auto")
        }
        if !(m.memoryTargetGB == 0 || MemoryConstants.targetRangeGB.contains(m.memoryTargetGB)) {
            err("model.memory_target_gb", "Memory target must be 0 (off) or 8–1 024 GiB", fix: "Use 0")
        }
        if !MemoryConstants.reserveRangeGB.contains(m.memoryReserveGB) {
            err("model.memory_reserve_gb", "Memory reserve must be 4–16 GiB", fix: "Use 6")
        }
        range("model.chunk", m.chunk, 16...256, "Prefill chunk")
        if !(1...2).contains(m.slots) {
            err("model.slots", "Slots must be 1 or 2", fix: "Use 1")
        } else if m.slots == 2 && m.ctx > MemoryConstants.twoSlotMaxCtx {
            // design §5.4.9: each slot reserves a full KV window, so 2 slots are offered up to 256K
            err("model.slots", "2 slots are offered up to a 256K context (each slot reserves a full KV window)",
                fix: "Use 1 slot")
        }
        if m.aliases.count > 32 { err("model.aliases", "At most 32 aliases") }
        if m.aliases.contains(where: { $0.isEmpty }) { err("model.aliases", "Aliases must not be empty") }
        // auto keeps the prompt cache (prefix reuse + rollback, perf-prefix-auto); mtp / lookup
        // still start every request cold
        if m.spec == .mtp || m.spec == .lookup {
            warn("model.spec", "mtp / lookup disable the prompt cache (every request re-prefills); auto keeps it")
        }
        if (2048...1_048_576).contains(m.ctx) {
            let est = MemoryEstimator(ramBytes: x.ramBytes).estimate(
                ctx: m.ctx, arena: m.arenaMB, slots: max(1, min(2, m.slots)), dense: m.dense, chunk: m.chunk,
                targetGB: m.memoryTargetGB, lmHead: m.lmHead, spec: m.spec, checkpoints: m.advanced.prefixCheckpoints, prefillBlock: m.advanced.prefillBlock)
            switch est.level {
            case .red:
                warn("model.arena_mb",
                     "Planned memory \(Format.gib(est.plannedSetBytes)) is \(Format.percent(est.plannedFraction, digits: 0)) of RAM — above the 60 % line where decode collapses",
                     fix: "Use auto arena")
            case .amber:
                warn("model.ctx",
                     "The auto arena had to drop to \(est.arenaMB / 1024) GiB for this context (decode is slower below 16 GiB)",
                     fix: "Pick a smaller context")
            case .ok: break
            }
            // Metal's working-set ceiling: the sysctl hint only when the GPU-bound set truly exceeds it
            if m.backend == .metal, let hint = est.ceilingHint {
                warn("model.arena_mb", hint, fix: m.arenaMB.isAutoMax ? "Pick a smaller context" : "Use auto-max")
            }
        }
        let a = m.advanced
        range("model.advanced.io_threads", a.ioThreads, 0...64, "I/O threads")
        range("model.advanced.prefetch_depth", a.prefetchDepth, 1...2, "Prefetch depth")
        range("model.advanced.prefetch_width", a.prefetchWidth, 0...512, "Prefetch width")
        if a.denseSkip.trimmingCharacters(in: .whitespaces).isEmpty {
            err("model.advanced.dense_skip", "Dense skip must not be empty (use \"none\" to quantize every class)")
        }
        range("model.advanced.dense_warm_threads", a.denseWarmThreads, 0...64, "Dense warm threads")
        range("model.advanced.mma_dense", a.mmaDense, 0...4096, "MMA dense threshold")
        range("model.advanced.spec_depth", a.specDepth, 0...8, "Spec depth")
        if m.spec == .mtp && a.specDepth > 3 { err("model.advanced.spec_depth", "With spec mtp the depth must be 1–3") }
        if a.lookupMinNgram < 1 || a.lookupNgram < a.lookupMinNgram {
            err("model.advanced.lookup_ngram", "Lookup n-gram must be ≥ min n-gram ≥ 1")
        }
        if a.mtp2Thresh < 0 || a.mtp2Q2Thresh < 0 { err("model.advanced.mtp2_thresh", "MTP thresholds must be ≥ 0") }
        if a.arenaWarmInterval < 0 { err("model.advanced.arena_warm_interval", "Snapshot interval must be ≥ 0") }
        range("model.advanced.arena_restore_pct", a.arenaRestorePct, 0...100, "Snapshot restore percentage")
        if !(a.stallFactor > 0) { err("model.advanced.stall_factor", "Stall factor must be > 0") }
        range("model.advanced.prefetch_vote", a.prefetchVote, 0...512, "Prefetch vote threshold")
        range("model.advanced.prefetch_vote_min_n", a.prefetchVoteMinN, 1...65536, "Prefetch filter minimum tokens")
        range("model.advanced.prefetch_top_b", a.prefetchTopB, 0...512, "Prefetch top-B")
        range("model.advanced.prefetch_budget", a.prefetchBudget, 0...512, "Prefetch read budget")
        range("model.advanced.prefill_block", a.prefillBlock, 0...8192, "Prefill block")
        range("model.advanced.mma_experts", a.mmaExperts, 0...4096, "MMA experts threshold")
        range("model.advanced.mma_dense_small", a.mmaDenseSmall, 0...16, "Small-batch dense threshold")
        if !(a.arenaSlruProtected >= 0.05 && a.arenaSlruProtected <= 0.95) {
            err("model.advanced.arena_slru_protected", "SLRU protected share must be 0.05–0.95")
        }
        if !a.kernelsDir.isEmpty {
            let kd = expandTilde(a.kernelsDir, home: x.home)
            if !x.isDirectory((kd as NSString).appendingPathComponent("kernels")) {
                err("model.advanced.kernels_dir", "No kernels/ folder under \(a.kernelsDir)", fix: "Clear (use the bundled kernels)")
            }
        }
        if !a.tekken.isEmpty && !x.fileExists(expandTilde(a.tekken, home: x.home)) {
            err("model.advanced.tekken", "Tokenizer file not found: \(a.tekken)", fix: "Clear (use the weights folder's)")
        }

        // ---- gen / reasoning
        let g = c.gen
        if !(0...2).contains(g.temperature) { err("gen.temperature", "Temperature must be in 0–2") }
        if !(g.topP > 0 && g.topP <= 1) { err("gen.top_p", "Top-p must be in (0, 1]") }
        if !(g.minP >= 0 && g.minP < 1) { err("gen.min_p", "Min-p must be in [0, 1)") }
        if let s = g.seed, s < 0 { err("gen.seed", "Seed must be ≥ 0 (or random)") }
        range("gen.max_tokens_default", g.maxTokensDefault, 1...1_048_576, "Default max tokens")
        if g.maxTokensDefault > m.ctx {
            warn("gen.max_tokens_default", "Default max tokens is above the context; requests are clamped to the context")
        }
        if g.stop.count > 8 { err("gen.stop", "At most 8 stop strings") }
        if g.stop.contains(where: { $0.isEmpty }) { err("gen.stop", "Stop strings must not be empty") }

        // ---- idle / app
        range("idle.minutes", c.idle.minutes, 0...720, "Idle minutes")
        range("app.log_retention_days", c.app.logRetentionDays, 1...365, "Log retention (days)")
        if !c.app.enginePath.isEmpty && !x.isExecutable(expandTilde(c.app.enginePath, home: x.home)) {
            err("app.engine_path", "Engine binary not found or not executable: \(c.app.enginePath)", fix: "Clear (use the bundled engine)")
        }

        // ---- app.updates (design §11)
        let u = c.app.updates
        if let s = u.skippedVersion, !UpdateSettingsRules.isValidSkippedVersion(s) {
            err("app.updates.skipped_version",
                "Skipped version must be a commit sha or a version tag (no spaces, at most 128 characters)", fix: "Clear")
        }
        if u.autoDownload {
            warn("app.updates.auto_download",
                 "Automatic download is not used in this version: a source checkout has nothing to pre-download (Update & Restart pulls and builds)")
        }
        return out
    }
}

/// The rules `app.updates.*` share with the server (src/server/config.cpp).
public enum UpdateSettingsRules {
    public static let maxSkippedVersionLength = 128

    /// A commit sha or a release tag: non-empty, ≤ 128 characters, printable ASCII without whitespace.
    public static func isValidSkippedVersion(_ s: String) -> Bool {
        guard !s.isEmpty, s.utf8.count <= maxSkippedVersionLength else { return false }
        return s.utf8.allSatisfy { $0 > 0x20 && $0 < 0x7F }
    }
}

extension Array where Element == ValidationIssue {
    public var errors: [ValidationIssue] { filter { $0.severity == .error } }
    public var warnings: [ValidationIssue] { filter { $0.severity == .warning } }
    public var hasErrors: Bool { contains { $0.severity == .error } }
    public func issues(for key: String) -> [ValidationIssue] { filter { $0.key == key } }
    /// Issues whose key starts with any of the prefixes ("model." covers the Model tab).
    public func issues(prefixes: [String]) -> [ValidationIssue] {
        filter { i in prefixes.contains { i.key.hasPrefix($0) } }
    }
}
