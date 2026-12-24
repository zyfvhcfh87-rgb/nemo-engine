import Foundation

// config.json (design §4): written atomically by the GUI, read by `nemo serve --config`.
// Unknown keys are preserved (ConfigDocument keeps the raw tree and overlays the typed values);
// secrets never live here (API key: Keychain → env NEMO_API_KEY).
//
// Server reality check (src/server/config.cpp `apply_config_doc`): a P1–P3 server reads
// network.{host,port,api_key_enabled,cors_origins,max_body_mb,queue_depth},
// model.{weights_dir,backend,ctx,arena_mb,dense,lm_head,spec,chunk,warm_start,slots (= 1),aliases,
// accept_any_model_name,advanced.{io_threads,prefetch,prefetch_depth,prefetch_width,dense_skip}},
// gen.*, reasoning.{default,policy,expose,history}, idle.*, app.log_level. A P4 server (contract) also
// reads the other model.advanced.* knobs, model.respect_dev_lock and model.slots 1–2. Everything else
// here is GUI-side (app.*, tools.*). idle.on_memory_pressure is read by both: the app watches memory
// pressure (and unloads an idle model at once on .critical), and a perf2-pressure-guard server unloads
// an idle model by itself after sustained critical pressure (reason "pressure").
// app.updates.{check,channel,auto_download,skipped_version} (P5, design §11) are GUI-only too; a P5
// server validates and round-trips them as restart-tier keys so a PUT of the whole document never
// rejects or drops them.

public enum Backend: String, CaseIterable, Sendable, Codable { case metal, cpu }
public enum Quant: String, CaseIterable, Sendable, Codable { case int8, bf16 }
public enum SpecMode: String, CaseIterable, Sendable, Codable { case off, auto, mtp, lookup }
public enum Policy: String, CaseIterable, Sendable, Codable { case client, force }
public enum Effort: String, CaseIterable, Sendable, Codable { case low, high, max }
public enum Expose: String, CaseIterable, Sendable, Codable { case separate, inline, hidden }
public enum History: String, CaseIterable, Sendable, Codable { case splice, verbatim }
public enum LoadOnStart: String, CaseIterable, Sendable, Codable { case eager, lazy }
public enum LogLevel: String, CaseIterable, Sendable, Codable { case warn, info, debug }
public enum SwDense: String, CaseIterable, Sendable, Codable { case off, multi, all }
/// `model.advanced.arena_policy`: expert-arena replacement (IO scheduling only; REPORT-perf-arena-slru.md).
public enum ArenaPolicy: String, CaseIterable, Sendable, Codable { case lru, slru }
/// `app.updates.check` (design §11): no automatic check, once after launch, or at most once a day.
public enum UpdateCheckMode: String, CaseIterable, Sendable, Codable { case off, launch, daily }
/// `app.updates.channel`: tagged GitHub releases, or commits on `main` (source builds; v1 default).
public enum UpdateChannel: String, CaseIterable, Sendable, Codable { case releases, main }

/// `model.arena_mb`: `"auto"` (≤ 24 GiB, 60 % rule), `"auto-max"` (opt-in: up to 38 GiB, clamped at load to
/// the measured headroom; perf-arena-automax) or MiB (8 192–38 912; 38 GiB = the largest single MTLBuffer).
public enum ArenaSetting: Sendable, Equatable, Hashable {
    case auto
    case autoMax
    case mb(Int)

    public var json: JSONValue {
        switch self {
        case .auto: return "auto"
        case .autoMax: return "auto-max"
        case .mb(let m): return .int(Int64(m))
        }
    }
}

public struct NemoConfig: Sendable, Equatable {
    public static let currentVersion = 1

    public var version: Int = NemoConfig.currentVersion
    public var network = Network()
    public var model = Model()
    public var gen = Gen()
    public var reasoning = Reasoning()
    public var tools = Tools()
    public var idle = Idle()
    public var app = AppSettings()

    public init() {}

    public struct Network: Sendable, Equatable {
        public var host = "127.0.0.1"
        public var port = 6366
        public var apiKeyEnabled = false
        public var corsOrigins: [String] = []
        public var maxBodyMB = 64
        public var queueDepth = 4
        public init() {}
    }

    public struct Model: Sendable, Equatable {
        public var weightsDir = "~/nemo-engine/weights"
        public var backend: Backend = .metal
        public var ctx = 1_048_576
        public var arenaMB: ArenaSetting = .autoMax
        /// `auto-max` only: arena + planned caches target in GiB (0 = off: request 38 GiB).
        public var memoryTargetGB = 0.0
        /// Extended clamp reserve in GiB (auto-max / manual > 24 GiB): kept free for macOS and other apps.
        public var memoryReserveGB = 6.0
        public var dense: Quant = .int8
        public var lmHead: Quant = .int8
        public var spec: SpecMode = .off
        public var chunk = 64
        public var warmStart = true
        /// 1–2 (P4): with 2, two conversations keep their prompt cache; each slot reserves a full KV window.
        public var slots = 1
        public var aliases = ["mistral-5-nano", "nemo"]
        public var acceptAnyModelName = true
        /// §10.5: the server takes the dev real-run lock (`~/nemo-engine/.realrun.lockdir`) while a model is
        /// loaded (P4 servers; older ones ignore the key).
        public var respectDevLock = true
        public var advanced = Advanced()
        public init() {}
    }

    /// Advanced engine knobs (§4 "Advanced (collapsed, all reload)"), all written to config.json under
    /// `model.advanced` (a P4 server reads every one; a P1–P3 server only the first five, so EngineArgs also
    /// passes the rest as flags when they differ from the engine default). Empty strings mean "engine default".
    public struct Advanced: Sendable, Equatable {
        public var ioThreads = 4
        public var prefetch = true
        public var prefetchDepth = 1
        public var prefetchWidth = 0
        public var denseSkip = "router,idx_k"
        public var denseWarmThreads = 8
        public var residentAtLoad = true
        public var swDense: SwDense = .multi
        public var mmaDense = 16              // 0 = off
        public var mmaXs = false
        public var specDepth = 0              // 0 = auto (6 / lookup 3 / mtp 1)
        public var lookupNgram = 3
        public var lookupMinNgram = 2
        public var mtp2Thresh = 0.6
        public var mtp2Q2Thresh = 0.35
        public var arenaWarmFile = ""         // "" = ~/.cache/nemo-engine/arena-warmstart.bin (shared with the CLI)
        public var arenaWarmInterval = 60.0
        public var arenaRestorePct = 50
        public var kernelsDir = ""            // "" = the app bundle's Resources (or the engine's built-in root)
        public var tekken = ""                // "" = <weights_dir>/tekken.json
        public var stallFactor = 3.0
        public var arenaPolicy: ArenaPolicy = .lru
        public var arenaSlruProtected = 0.67  // slru: protected segment share of the slots (0.05–0.95)
        public var prefixPersist = true      // keep each slot's prefix cache across unload / reload (spec off)
        public var prefixPersistFile = ""     // "" = ~/.cache/nemo-engine/prefix-state.bin; slot k: <file>.slot<k>
        public var prefixCheckpoints = 4      // 0 = off; GDP prefix checkpoints per slot (spec off / auto, 0–64)
        // Prefill prefetch selection (REPORT-perf-prefetch-mtp.md, REPORT-perf2-prefetch-budget.md); IO only.
        public var prefetchVote = 0           // 0–512; 0/1 = every predicted expert
        public var prefetchVoteMinN = 16      // the vote / top-B / budget filter applies to forwards of ≥ N tokens
        public var prefetchTopB = 0           // 0–512; 0 = no cap
        public var prefetchBudget = 0         // 0–512; 0 = off; reads per MoE layer per prefill forward, most votes first
        public var prefetchFirstMoe = false
        public var demoteUnusedPrefetch = true
        public var mtpAppendKvOnly = false    // cache-only MTP rows (bitwise the same)
        public var prefillBlock = 1024        // 0–8192; 0 = off; long prompts run layer by layer over blocks of ≤ N tokens
        public var mmaExperts = 16            // 0 = off; prefill experts on the GPU tensor units for forwards of ≥ N tokens
        public var mmaExpertsXs = false       // their inputs as fp16 hi + lo
        public var mmaDenseSmall = 0          // 0–16; 0 = off; dense math of N..15-token draft checks on the GPU tensor units
        public var prefixSpill = true         // spill a long prefix cache to disk before a request replaces it (spec off)
        public var prefixSpillFile = ""       // "" = ~/.cache/nemo-engine/prefix-spill.bin; bank entry k: <file>.<k>
        public var prefixSpillMinTokens = 1024  // only caches at least this long are spilled (1–1048576)
        public init() {}
    }

    public struct Gen: Sendable, Equatable {
        public var temperature = 1.0
        public var topP = 1.0
        public var minP = 0.005
        public var seed: Int64? = nil
        public var maxTokensDefault = 4096
        public var stop: [String] = []
        public var samplingPolicy: Policy = .client
        public init() {}
    }

    public struct Reasoning: Sendable, Equatable {
        public var `default`: Effort = .high
        public var policy: Policy = .client
        public var expose: Expose = .separate
        public var history: History = .splice
        public init() {}
    }

    public struct Tools: Sendable, Equatable {
        public var enabled = true
        public init() {}
    }

    public struct Idle: Sendable, Equatable {
        public var minutes = 15
        public var autoload = true
        public var loadOnStart: LoadOnStart = .eager
        public var onMemoryPressure = true
        public init() {}
    }

    public struct AppSettings: Sendable, Equatable {
        public var launchAtLogin = false
        public var startServerOnLaunch = true
        public var logLevel: LogLevel = .info
        public var logRetentionDays = 7
        public var logPrompts = false
        public var notifications = Notifications()
        /// Advanced → engine path ("" = bundle Contents/Helpers/nemo, else env NEMO_ENGINE_BIN).
        public var enginePath = ""
        /// §11 in-app updates (GUI-side; a P5 server validates and round-trips them, restart tier).
        public var updates = Updates()
        public init() {}
    }

    /// `app.updates` (design §11). v1 is source-checkout mode only, so the channel defaults to `main`.
    public struct Updates: Sendable, Equatable {
        public var check: UpdateCheckMode = .launch
        public var channel: UpdateChannel = .main
        /// Ignored in v1: a source checkout has nothing to pre-download (the UI says so).
        public var autoDownload = false
        /// The update the user skipped: a full commit sha (channel main) or a release tag. nil = none.
        public var skippedVersion: String? = nil
        public init() {}
    }

    public struct Notifications: Sendable, Equatable {
        public var crash = true
        public var loadFailed = true
        public var portBusy = true
        public var clamped = true
        public var idleUnload = false
        public init() {}
    }
}

// MARK: - JSON mapping (design key names and order)

extension NemoConfig {
    /// The typed values in the §4 document shape and key order.
    public func toJSON() -> JSONValue {
        let a = model.advanced
        let n = app.notifications
        let netJ: [(String, JSONValue)] = [
            ("host", .string(network.host)), ("port", .int(Int64(network.port))),
            ("api_key_enabled", .bool(network.apiKeyEnabled)),
            ("cors_origins", .array(network.corsOrigins.map { JSONValue.string($0) })),
            ("max_body_mb", .int(Int64(network.maxBodyMB))), ("queue_depth", .int(Int64(network.queueDepth))),
        ]
        let advJ: [(String, JSONValue)] = [
            ("io_threads", .int(Int64(a.ioThreads))), ("prefetch", .bool(a.prefetch)),
            ("prefetch_depth", .int(Int64(a.prefetchDepth))), ("prefetch_width", .int(Int64(a.prefetchWidth))),
            ("dense_skip", .string(a.denseSkip)),
            ("dense_warm_threads", .int(Int64(a.denseWarmThreads))), ("resident_at_load", .bool(a.residentAtLoad)),
            ("sw_dense", .string(a.swDense.rawValue)), ("mma_dense", .int(Int64(a.mmaDense))), ("mma_xs", .bool(a.mmaXs)),
            ("spec_depth", .int(Int64(a.specDepth))), ("lookup_ngram", .int(Int64(a.lookupNgram))),
            ("lookup_min_ngram", .int(Int64(a.lookupMinNgram))),
            ("mtp2_thresh", .double(a.mtp2Thresh)), ("mtp2_q2_thresh", .double(a.mtp2Q2Thresh)),
            ("arena_warm_file", .string(a.arenaWarmFile)), ("arena_warm_interval", .double(a.arenaWarmInterval)),
            ("arena_restore_pct", .int(Int64(a.arenaRestorePct))),
            ("kernels_dir", .string(a.kernelsDir)), ("tekken", .string(a.tekken)), ("stall_factor", .double(a.stallFactor)),
            ("arena_policy", .string(a.arenaPolicy.rawValue)), ("arena_slru_protected", .double(a.arenaSlruProtected)),
            ("prefix_persist", .bool(a.prefixPersist)), ("prefix_persist_file", .string(a.prefixPersistFile)),
            ("prefix_checkpoints", .int(Int64(a.prefixCheckpoints))),
            ("prefix_spill", .bool(a.prefixSpill)), ("prefix_spill_file", .string(a.prefixSpillFile)),
            ("prefix_spill_min_tokens", .int(Int64(a.prefixSpillMinTokens))),
            ("prefetch_vote", .int(Int64(a.prefetchVote))), ("prefetch_vote_min_n", .int(Int64(a.prefetchVoteMinN))),
            ("prefetch_top_b", .int(Int64(a.prefetchTopB))), ("prefetch_budget", .int(Int64(a.prefetchBudget))),
            ("prefetch_first_moe", .bool(a.prefetchFirstMoe)), ("demote_unused_prefetch", .bool(a.demoteUnusedPrefetch)),
            ("mtp_append_kv_only", .bool(a.mtpAppendKvOnly)), ("prefill_block", .int(Int64(a.prefillBlock))),
            ("mma_experts", .int(Int64(a.mmaExperts))), ("mma_experts_xs", .bool(a.mmaExpertsXs)),
            ("mma_dense_small", .int(Int64(a.mmaDenseSmall))),
        ]
        let modelJ: [(String, JSONValue)] = [
            ("weights_dir", .string(model.weightsDir)), ("backend", .string(model.backend.rawValue)),
            ("ctx", .int(Int64(model.ctx))), ("arena_mb", model.arenaMB.json),
            ("memory_target_gb", .double(model.memoryTargetGB)), ("memory_reserve_gb", .double(model.memoryReserveGB)),
            ("dense", .string(model.dense.rawValue)), ("lm_head", .string(model.lmHead.rawValue)),
            ("spec", .string(model.spec.rawValue)), ("chunk", .int(Int64(model.chunk))),
            ("warm_start", .bool(model.warmStart)), ("slots", .int(Int64(model.slots))),
            ("aliases", .array(model.aliases.map { JSONValue.string($0) })),
            ("accept_any_model_name", .bool(model.acceptAnyModelName)),
            ("advanced", .object(JSONObject(advJ))),
            ("respect_dev_lock", .bool(model.respectDevLock)),
        ]
        let genJ: [(String, JSONValue)] = [
            ("temperature", .double(gen.temperature)), ("top_p", .double(gen.topP)), ("min_p", .double(gen.minP)),
            ("seed", gen.seed.map { JSONValue.int($0) } ?? .null),
            ("max_tokens_default", .int(Int64(gen.maxTokensDefault))),
            ("stop", .array(gen.stop.map { JSONValue.string($0) })), ("sampling_policy", .string(gen.samplingPolicy.rawValue)),
        ]
        let reJ: [(String, JSONValue)] = [
            ("default", .string(reasoning.default.rawValue)), ("policy", .string(reasoning.policy.rawValue)),
            ("expose", .string(reasoning.expose.rawValue)), ("history", .string(reasoning.history.rawValue)),
        ]
        let idleJ: [(String, JSONValue)] = [
            ("minutes", .int(Int64(idle.minutes))), ("autoload", .bool(idle.autoload)),
            ("load_on_start", .string(idle.loadOnStart.rawValue)), ("on_memory_pressure", .bool(idle.onMemoryPressure)),
        ]
        let u = app.updates
        let updJ: [(String, JSONValue)] = [
            ("check", .string(u.check.rawValue)), ("channel", .string(u.channel.rawValue)),
            ("auto_download", .bool(u.autoDownload)),
            ("skipped_version", u.skippedVersion.map { JSONValue.string($0) } ?? .null),
        ]
        let notJ: [(String, JSONValue)] = [
            ("crash", .bool(n.crash)), ("load_failed", .bool(n.loadFailed)), ("port_busy", .bool(n.portBusy)),
            ("clamped", .bool(n.clamped)), ("idle_unload", .bool(n.idleUnload)),
        ]
        let appJ: [(String, JSONValue)] = [
            ("launch_at_login", .bool(app.launchAtLogin)), ("start_server_on_launch", .bool(app.startServerOnLaunch)),
            ("log_level", .string(app.logLevel.rawValue)), ("log_retention_days", .int(Int64(app.logRetentionDays))),
            ("log_prompts", .bool(app.logPrompts)),
            ("notifications", .object(JSONObject(notJ))),
            ("updates", .object(JSONObject(updJ))),
            ("engine_path", .string(app.enginePath)),
        ]
        let root: [(String, JSONValue)] = [
            ("version", .int(Int64(version))),
            ("network", .object(JSONObject(netJ))),
            ("model", .object(JSONObject(modelJ))),
            ("gen", .object(JSONObject(genJ))),
            ("reasoning", .object(JSONObject(reJ))),
            ("tools", .object(JSONObject([("enabled", .bool(tools.enabled))]))),
            ("idle", .object(JSONObject(idleJ))),
            ("app", .object(JSONObject(appJ))),
        ]
        return .object(JSONObject(root))
    }

    /// Lenient decode: missing keys take the defaults; a present key with the wrong type or an
    /// unknown enum value keeps the default and is reported in `issues` ("model.ctx: must be an
    /// integer"). Unknown keys are not an issue (they are preserved by ConfigDocument).
    public init(json: JSONValue, issues: inout [String]) {
        self.init()
        let r = Reader()
        let root = json.objectValue
        if let v = root?["version"] { version = r.int(v, "version") ?? version }
        let net = r.section(root, "network")
        let mo = r.section(root, "model")
        let adv = r.section(mo, "advanced", prefix: "model.")
        let ge = r.section(root, "gen")
        let re = r.section(root, "reasoning")
        let to = r.section(root, "tools")
        let id = r.section(root, "idle")
        let ap = r.section(root, "app")
        let no = r.section(ap, "notifications", prefix: "app.")
        let up = r.section(ap, "updates", prefix: "app.")

        r.read(net, "network.host", &network.host)
        r.read(net, "network.port", &network.port)
        r.read(net, "network.api_key_enabled", &network.apiKeyEnabled)
        r.read(net, "network.cors_origins", &network.corsOrigins)
        r.read(net, "network.max_body_mb", &network.maxBodyMB)
        r.read(net, "network.queue_depth", &network.queueDepth)

        r.read(mo, "model.weights_dir", &model.weightsDir)
        r.readEnum(mo, "model.backend", &model.backend)
        r.read(mo, "model.ctx", &model.ctx)
        if let v = mo?["arena_mb"] {
            if v.stringValue == "auto" {
                model.arenaMB = .auto
            } else if v.stringValue == "auto-max" {
                model.arenaMB = .autoMax
            } else if let i = v.intValue {
                model.arenaMB = .mb(Int(i))
            } else {
                r.issue("model.arena_mb", "must be \"auto\", \"auto-max\" or an integer")
            }
        }
        r.read(mo, "model.memory_target_gb", &model.memoryTargetGB)
        r.read(mo, "model.memory_reserve_gb", &model.memoryReserveGB)
        r.readEnum(mo, "model.dense", &model.dense)
        r.readEnum(mo, "model.lm_head", &model.lmHead)
        r.readEnum(mo, "model.spec", &model.spec)
        r.read(mo, "model.chunk", &model.chunk)
        r.read(mo, "model.warm_start", &model.warmStart)
        r.read(mo, "model.slots", &model.slots)
        r.read(mo, "model.aliases", &model.aliases)
        r.read(mo, "model.accept_any_model_name", &model.acceptAnyModelName)
        r.read(mo, "model.respect_dev_lock", &model.respectDevLock)

        var a = model.advanced
        r.read(adv, "model.advanced.io_threads", &a.ioThreads)
        r.read(adv, "model.advanced.prefetch", &a.prefetch)
        r.read(adv, "model.advanced.prefetch_depth", &a.prefetchDepth)
        r.read(adv, "model.advanced.prefetch_width", &a.prefetchWidth)
        r.read(adv, "model.advanced.dense_skip", &a.denseSkip)
        r.read(adv, "model.advanced.dense_warm_threads", &a.denseWarmThreads)
        r.read(adv, "model.advanced.resident_at_load", &a.residentAtLoad)
        r.readEnum(adv, "model.advanced.sw_dense", &a.swDense)
        r.read(adv, "model.advanced.mma_dense", &a.mmaDense)
        r.read(adv, "model.advanced.mma_xs", &a.mmaXs)
        r.read(adv, "model.advanced.spec_depth", &a.specDepth)
        r.read(adv, "model.advanced.lookup_ngram", &a.lookupNgram)
        r.read(adv, "model.advanced.lookup_min_ngram", &a.lookupMinNgram)
        r.read(adv, "model.advanced.mtp2_thresh", &a.mtp2Thresh)
        r.read(adv, "model.advanced.mtp2_q2_thresh", &a.mtp2Q2Thresh)
        r.read(adv, "model.advanced.arena_warm_file", &a.arenaWarmFile)
        r.read(adv, "model.advanced.arena_warm_interval", &a.arenaWarmInterval)
        r.read(adv, "model.advanced.arena_restore_pct", &a.arenaRestorePct)
        r.read(adv, "model.advanced.kernels_dir", &a.kernelsDir)
        r.read(adv, "model.advanced.tekken", &a.tekken)
        r.read(adv, "model.advanced.stall_factor", &a.stallFactor)
        r.readEnum(adv, "model.advanced.arena_policy", &a.arenaPolicy)
        r.read(adv, "model.advanced.arena_slru_protected", &a.arenaSlruProtected)
        r.read(adv, "model.advanced.prefix_persist", &a.prefixPersist)
        r.read(adv, "model.advanced.prefix_persist_file", &a.prefixPersistFile)
        r.read(adv, "model.advanced.prefix_checkpoints", &a.prefixCheckpoints)
        r.read(adv, "model.advanced.prefix_spill", &a.prefixSpill)
        r.read(adv, "model.advanced.prefix_spill_file", &a.prefixSpillFile)
        r.read(adv, "model.advanced.prefix_spill_min_tokens", &a.prefixSpillMinTokens)
        r.read(adv, "model.advanced.prefetch_vote", &a.prefetchVote)
        r.read(adv, "model.advanced.prefetch_vote_min_n", &a.prefetchVoteMinN)
        r.read(adv, "model.advanced.prefetch_top_b", &a.prefetchTopB)
        r.read(adv, "model.advanced.prefetch_budget", &a.prefetchBudget)
        r.read(adv, "model.advanced.prefetch_first_moe", &a.prefetchFirstMoe)
        r.read(adv, "model.advanced.demote_unused_prefetch", &a.demoteUnusedPrefetch)
        r.read(adv, "model.advanced.mtp_append_kv_only", &a.mtpAppendKvOnly)
        r.read(adv, "model.advanced.prefill_block", &a.prefillBlock)
        r.read(adv, "model.advanced.mma_experts", &a.mmaExperts)
        r.read(adv, "model.advanced.mma_experts_xs", &a.mmaExpertsXs)
        r.read(adv, "model.advanced.mma_dense_small", &a.mmaDenseSmall)
        model.advanced = a

        r.read(ge, "gen.temperature", &gen.temperature)
        r.read(ge, "gen.top_p", &gen.topP)
        r.read(ge, "gen.min_p", &gen.minP)
        if let v = ge?["seed"] {
            if v.isNull { gen.seed = nil } else if let i = v.intValue { gen.seed = i } else { r.issue("gen.seed", "must be null or an integer") }
        }
        r.read(ge, "gen.max_tokens_default", &gen.maxTokensDefault)
        r.read(ge, "gen.stop", &gen.stop)
        r.readEnum(ge, "gen.sampling_policy", &gen.samplingPolicy)

        r.readEnum(re, "reasoning.default", &reasoning.default)
        r.readEnum(re, "reasoning.policy", &reasoning.policy)
        r.readEnum(re, "reasoning.expose", &reasoning.expose)
        r.readEnum(re, "reasoning.history", &reasoning.history)

        r.read(to, "tools.enabled", &tools.enabled)

        r.read(id, "idle.minutes", &idle.minutes)
        r.read(id, "idle.autoload", &idle.autoload)
        r.readEnum(id, "idle.load_on_start", &idle.loadOnStart)
        r.read(id, "idle.on_memory_pressure", &idle.onMemoryPressure)

        r.read(ap, "app.launch_at_login", &app.launchAtLogin)
        r.read(ap, "app.start_server_on_launch", &app.startServerOnLaunch)
        r.readEnum(ap, "app.log_level", &app.logLevel)
        r.read(ap, "app.log_retention_days", &app.logRetentionDays)
        r.read(ap, "app.log_prompts", &app.logPrompts)
        r.read(ap, "app.engine_path", &app.enginePath)
        r.read(no, "app.notifications.crash", &app.notifications.crash)
        r.read(no, "app.notifications.load_failed", &app.notifications.loadFailed)
        r.read(no, "app.notifications.port_busy", &app.notifications.portBusy)
        r.read(no, "app.notifications.clamped", &app.notifications.clamped)
        r.read(no, "app.notifications.idle_unload", &app.notifications.idleUnload)
        r.readEnum(up, "app.updates.check", &app.updates.check)
        r.readEnum(up, "app.updates.channel", &app.updates.channel)
        r.read(up, "app.updates.auto_download", &app.updates.autoDownload)
        if let v = up?["skipped_version"] {
            if v.isNull {
                app.updates.skippedVersion = nil
            } else if let s = v.stringValue {
                app.updates.skippedVersion = s
            } else {
                r.issue("app.updates.skipped_version", "must be null or a string")
            }
        }
        issues.append(contentsOf: r.issues)
    }

    public init(json: JSONValue) {
        var ignored: [String] = []
        self.init(json: json, issues: &ignored)
    }
}

/// Typed field reader with per-key issues (the key name is the last path component).
private final class Reader {
    var issues: [String] = []

    func issue(_ path: String, _ msg: String) { issues.append("\(path): \(msg)") }

    func section(_ parent: JSONObject?, _ name: String, prefix: String = "") -> JSONObject? {
        guard let v = parent?[name], !v.isNull else { return nil }
        guard let o = v.objectValue else {
            issue(prefix + name, "must be an object")
            return nil
        }
        return o
    }

    func int(_ v: JSONValue, _ path: String) -> Int? {
        guard let i = v.intValue, let x = Int(exactly: i) else {
            issue(path, "must be an integer")
            return nil
        }
        return x
    }

    private func key(_ path: String) -> String { String(path.split(separator: ".").last ?? "") }

    func read(_ o: JSONObject?, _ path: String, _ out: inout Int) {
        guard let v = o?[key(path)] else { return }
        if let x = int(v, path) { out = x }
    }
    func read(_ o: JSONObject?, _ path: String, _ out: inout Double) {
        guard let v = o?[key(path)] else { return }
        if let d = v.doubleValue { out = d } else { issue(path, "must be a number") }
    }
    func read(_ o: JSONObject?, _ path: String, _ out: inout Bool) {
        guard let v = o?[key(path)] else { return }
        if let b = v.boolValue { out = b } else { issue(path, "must be true or false") }
    }
    func read(_ o: JSONObject?, _ path: String, _ out: inout String) {
        guard let v = o?[key(path)] else { return }
        if let s = v.stringValue { out = s } else { issue(path, "must be a string") }
    }
    func read(_ o: JSONObject?, _ path: String, _ out: inout [String]) {
        guard let v = o?[key(path)] else { return }
        if let a = v.stringArray { out = a } else { issue(path, "must be an array of strings") }
    }
    func readEnum<E: RawRepresentable & CaseIterable>(_ o: JSONObject?, _ path: String, _ out: inout E) where E.RawValue == String {
        guard let v = o?[key(path)] else { return }
        if let s = v.stringValue, let e = E(rawValue: s) {
            out = e
        } else {
            issue(path, "must be one of " + E.allCases.map(\.rawValue).joined(separator: "|"))
        }
    }
}

// MARK: - Codable (bridged through JSONValue so the document shape is the §4 one)

extension NemoConfig: Codable {
    public init(from decoder: Decoder) throws {
        self.init(json: try JSONValue(from: decoder))
    }
    public func encode(to encoder: Encoder) throws {
        try toJSON().encode(to: encoder)
    }
}

// MARK: - document (typed values + preserved unknown keys)

/// A config.json document: the raw tree as read (unknown keys, their order) plus the typed config.
public struct ConfigDocument: Sendable, Equatable {
    public var raw: JSONValue
    public var config: NemoConfig
    /// Decode problems in the file as read (the affected keys fell back to defaults).
    public var issues: [String]

    public init(config: NemoConfig = NemoConfig(), raw: JSONValue = .object(JSONObject())) {
        self.raw = raw
        self.config = config
        self.issues = []
    }

    public init(parsing data: Data) throws {
        var raw = try JSONValue.parse(data)
        guard raw.objectValue != nil else { throw JSONParseError(message: "config.json must be a JSON object", offset: 0) }
        raw = ConfigMigration.migrate(raw)
        var issues: [String] = []
        self.config = NemoConfig(json: raw, issues: &issues)
        self.raw = raw
        self.issues = issues
    }

    /// The document to write / PUT: the raw tree with every typed value overlaid.
    public var json: JSONValue { raw.merged(with: config.toJSON()) }

    public func serialized() -> String { json.serialized(pretty: true) }
}

/// `version` bumps run a migration here (design §4). Version 1 is the first schema.
public enum ConfigMigration {
    public static func migrate(_ doc: JSONValue) -> JSONValue {
        guard var o = doc.objectValue else { return doc }
        let v = o["version"]?.intValue ?? 0
        if v < 1 {
            // pre-versioned documents: same keys as v1
            o["version"] = .int(1)
        }
        // v > current: newer app wrote it; keep everything (unknown keys are preserved) and do
        // not downgrade the version number.
        return .object(o)
    }
}

/// Reads / writes ~/Library/Application Support/NemoEngine/config.json atomically.
public struct ConfigStore: Sendable {
    public let url: URL

    public init(url: URL = ConfigStore.defaultURL) { self.url = url }

    public static var supportDir: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/NemoEngine", isDirectory: true)
    }
    public static var defaultURL: URL { supportDir.appendingPathComponent("config.json") }

    /// Missing file → defaults (nothing written yet). Unreadable JSON throws (the GUI shows it and
    /// offers to reset; it never silently overwrites a hand-edited file it cannot parse).
    public func load() throws -> ConfigDocument {
        guard FileManager.default.fileExists(atPath: url.path) else { return ConfigDocument() }
        return try ConfigDocument(parsing: try Data(contentsOf: url))
    }

    public func save(_ doc: ConfigDocument) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(doc.serialized().utf8).write(to: url, options: [.atomic])
    }
}

/// `~` / `~/…` → the home directory (the server does the same for weights_dir and --config only;
/// every other path the GUI passes as a flag is expanded here first).
public func expandTilde(_ path: String, home: String = NSHomeDirectory()) -> String {
    if path == "~" { return home }
    if path.hasPrefix("~/") { return home + String(path.dropFirst(1)) }
    return path
}
