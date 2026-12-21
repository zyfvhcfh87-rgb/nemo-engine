import AppKit
import NemoKit
import Observation
import ServiceManagement
import SwiftUI
import UserNotifications

/// The app's single source of truth (design §1/§2/§6): config (config.json + Keychain), the
/// server (its own child, or an orphan adopted through server.lock), the admin connection
/// (/admin/events + 1 Hz /admin/status poll), logs, memory-pressure unload, and the §1 state machine
/// (NemoKit.ServerMachine).
@MainActor
@Observable
final class AppModel {
    // MARK: config
    var config: NemoConfig {
        didSet { if config != oldValue { configChanged(from: oldValue) } }
    }
    @ObservationIgnored private var rawDoc: JSONValue
    private(set) var configLoadError: String?
    let store = ConfigStore()
    let secrets: SecretStore = Keychain()
    private(set) var apiKeyPresent: Bool
    /// Inline validation of the current settings (no port probe while editing).
    private(set) var issues: [ValidationIssue] = []
    /// Server answers to the last PUT /admin/config.
    private(set) var applyErrors: [ConfigPutResult.KeyError] = []
    private(set) var pendingReload: [String] = []
    private(set) var pendingRestart: [String] = []
    private(set) var savedAt: Date?

    // MARK: server
    private(set) var machine = ServerMachine()
    var phase: ServerPhase { machine.phase }
    /// A server process exists (also in `error` after a failed load, where it keeps listening).
    var serverAlive: Bool { machine.processAlive }
    private(set) var status: AdminStatus?
    private(set) var unresponsive = false
    private(set) var lastExit: ServerExit?
    private(set) var lastRequest: RequestSummary?
    private(set) var portOwner: String?
    private(set) var logFileURL: URL?
    private(set) var engine: ResolvedEngine?
    private(set) var loadStartedAt: Date?
    private(set) var lastLoadSeconds: Double = UserDefaults.standard.double(forKey: "lastLoadSeconds") > 0
        ? UserDefaults.standard.double(forKey: "lastLoadSeconds") : 6.0
    private(set) var logs = LogBuffer(capacity: 5000)
    var toast: String?

    // MARK: orphan adoption (server.lock) and auto-idle
    let serverLock = ServerLock()
    /// A live server found through server.lock that this app does not supervise (`.alive` / `.unresponsive`):
    /// the banner with Adopt / Stop it. nil = no banner.
    private(set) var orphan: OrphanVerdict?
    private(set) var orphanBusy = false
    /// Set while supervising an adopted server (its lock document).
    private(set) var adoptedInfo: ServerLockInfo?
    /// Why the GUI itself unloaded the model (the server only reports `manual`).
    private(set) var unloadCause: UnloadCause?
    private(set) var memoryPressureLevel: MemoryPressureLevel = .normal

    @ObservationIgnored private var process: (any ServerHandle)?
    @ObservationIgnored private var client: AdminClient?
    @ObservationIgnored private var adminToken = makeAdminToken()
    /// The admin token of the server the client talks to (ours, or the adopted server's from its lock).
    @ObservationIgnored private var connectedToken: String?
    @ObservationIgnored private var startInFlight = false
    /// The launch-time start was held back because another server holds server.lock.
    @ObservationIgnored private var launchStartDeferred: Bool?
    @ObservationIgnored private var lastPressureUnload: Date?
    /// A critical event arrived while a request ran: re-check once the server is `ready` again.
    @ObservationIgnored private var pressureRecheck = false
    @ObservationIgnored private var processTask: Task<Void, Never>?
    @ObservationIgnored private var eventsTask: Task<Void, Never>?
    @ObservationIgnored private var pollTask: Task<Void, Never>?
    @ObservationIgnored private var applyTask: Task<Void, Never>?
    @ObservationIgnored private var missedPolls = 0
    @ObservationIgnored private var notifiedClamp = false
    @ObservationIgnored private var memoryPressure: DispatchSourceMemoryPressure?
    private(set) var launchedAtLogin = false

    // MARK: in-app updates (§11, P5)
    let updates = UpdateController()

    init() {
        var doc = ConfigDocument()
        do {
            doc = try store.load()
        } catch {
            configLoadError = "config.json could not be read (\(error)); using defaults — saving will replace it."
        }
        rawDoc = doc.raw
        config = doc.config
        apiKeyPresent = secrets.read()?.isEmpty == false
        if !doc.issues.isEmpty { configLoadError = "config.json: " + doc.issues.joined(separator: "; ") }
        revalidate()
        startMemoryPressureWatch()
        updates.app = self
    }

    /// Called once the app finished launching: look for a server left running by an earlier app
    /// (server.lock), then start ours if the setting says so. A login launch always starts it lazy (§1:
    /// 30 GB are not claimed at login). A live orphan holds the start back and shows Adopt / Stop it.
    ///
    /// After an Update & Restart (§11) the relaunch marker decides instead: the model loads again if it was
    /// loaded, the server starts lazy if it was idle-unloaded, and stays stopped if it was stopped.
    func didFinishLaunching(launchedAtLogin login: Bool) {
        launchedAtLogin = login
        let marker = updates.consumeRelaunchMarker()
        if let m = marker {
            appendLog("relaunched after an update (was \(m.fromCommit), now \(updates.build.commit)); server: \(m.start.rawValue)", level: .info)
        }
        Task {
            let v = await scanForOrphan(userInitiated: false)
            if Self.blocksStart(v) {
                if config.app.startServerOnLaunch || (marker.map { $0.start != .none } ?? false) { launchStartDeferred = login }
                return
            }
            if let m = marker {
                restoreServer(m.start)
                return
            }
            guard config.app.startServerOnLaunch else { return }
            start(lazy: login)   // otherwise idle.load_on_start (config.json) decides
        }
        updates.startSchedule()   // the automatic check runs in the background after startup
    }

    /// The §11 Restart rule: `.eager` starts the server and loads the model, `.lazy` starts it unloaded.
    func restoreServer(_ intent: RelaunchMarker.ServerStart) {
        switch intent {
        case .none: break
        case .lazy: start(lazy: true)
        case .eager: start(eager: true)
        }
    }

    // MARK: - derived

    var bundleVersion: String { updates.build.displayVersion }

    var port: Int { machine.listen?.port ?? config.network.port }
    var snippetContext: SnippetContext {
        var s = SnippetContext(config: config)
        s.port = port
        if let ctx = status?.model?.ctx, phase.isModelLoaded { s.ctx = ctx }
        return s
    }
    var openAIURL: String { snippetContext.openAIBaseURL }
    var anthropicURL: String { snippetContext.anthropicBaseURL }

    var estimator: MemoryEstimator { MemoryEstimator() }
    var estimate: MemoryEstimate {
        estimator.estimate(ctx: config.model.ctx, arena: config.model.arenaMB, slots: max(1, min(2, config.model.slots)),
                           dense: config.model.dense, chunk: config.model.chunk, targetGB: config.model.memoryTargetGB,
                           lmHead: config.model.lmHead, spec: config.model.spec,
                           checkpoints: config.model.advanced.prefixCheckpoints, prefillBlock: config.model.advanced.prefillBlock)
    }

    /// What the connected server can do (P4 vs earlier), from its status.
    var capabilities: ServerCapabilities { ServerCapabilities(status: status) }

    /// The autoload policy in force: the server's when it reports one, else config.json's.
    var autoload: Bool { IdleDisplay.autoload(status: status?.idle, config: config.idle.autoload) }

    /// Seconds until the idle unload, when the server schedules one (P4: status.idle.unload_at); nil when
    /// absent or stale.
    func idleRemaining(now: Date = Date()) -> Double? {
        IdleDisplay.remaining(unloadAt: status?.idle?.unloadAt, phase: phase, now: now)
    }

    /// The menu-bar / Dashboard status line ("Ready · unloads in 12:40").
    func statusLine(now: Date = Date()) -> String {
        StatusText.line(phase: phase, idle: status?.idle, autoload: autoload, unloadCause: unloadCause,
                        portOwner: portOwner, now: now)
    }

    /// The Dashboard "Idle unload" row.
    func idleSummary(now: Date = Date()) -> String? {
        IdleDisplay.summary(idle: status?.idle, phase: phase, configMinutes: config.idle.minutes, autoload: autoload, now: now)
    }

    /// The dev real-run lock line (only when the server reports `dev_lock`).
    var devLockLine: String? {
        guard let d = status?.devLock else { return nil }
        let owner = d.held == true ? nil : DevLockDisplay.diskOwner(path: expandTilde(d.path ?? DevLockDisplay.defaultPath))
        return DevLockDisplay.describe(d, respect: config.model.respectDevLock, diskOwner: owner)
    }

    /// Load progress 0…1 = elapsed / last measured load time (design §1 "Load progress").
    func loadProgress(now: Date = Date()) -> Double? {
        guard case .loading = phase, let t0 = loadStartedAt else { return nil }
        return min(0.97, now.timeIntervalSince(t0) / max(0.5, lastLoadSeconds))
    }

    var weightsMissing: [String] {
        WeightsCheck.missing(in: expandTilde(config.model.weightsDir), fileExists: { FileManager.default.fileExists(atPath: $0) })
    }

    // MARK: - config editing

    private func configChanged(from old: NemoConfig) {
        revalidate()
        if old.app.launchAtLogin != config.app.launchAtLogin { applyLaunchAtLogin() }
        applyTask?.cancel()
        applyTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: 400_000_000)
            guard !Task.isCancelled else { return }
            await self?.saveAndApply()
        }
    }

    func revalidate() {
        issues = Validator.validate(config, context: ValidationContext(apiKeyPresent: apiKeyPresent))
    }

    /// Writes config.json (when valid) and, if the server runs, PUTs it (design §4 tiers).
    func saveAndApply() async {
        guard !issues.hasErrors else { return }
        let doc = ConfigDocument(config: config, raw: rawDoc)
        do {
            try store.save(doc)
            rawDoc = doc.json
            savedAt = Date()
            configLoadError = nil
        } catch {
            toast = "Could not save config.json: \(error.localizedDescription)"
            return
        }
        guard let c = client, serverAlive else { return }
        do {
            let r = try await c.putConfig(doc.json)
            applyErrors = r.errors
            if r.errors.isEmpty {
                let caps = capabilities
                pendingReload = Array(Set(pendingReload + r.engineReloadKeys(caps))).sorted()
                pendingRestart = Array(Set(pendingRestart + r.engineRestartKeys(caps))).sorted()
            }
        } catch {
            appendLog("PUT /admin/config failed: \(error)", level: .warn)
        }
    }

    func issues(for key: String) -> [ValidationIssue] { issues.issues(for: key) }

    // MARK: - API key (Keychain)

    func setAPIKey(_ key: String) {
        do {
            if key.isEmpty { try secrets.delete() } else { try secrets.write(key) }
            apiKeyPresent = !key.isEmpty
            revalidate()
            if config.network.apiKeyEnabled, serverAlive { pendingRestart = Array(Set(pendingRestart + ["network.api_key"])).sorted() }
        } catch {
            toast = "\(error)"
        }
    }

    func readAPIKey() -> String? { secrets.read() }

    // MARK: - lifecycle

    /// Start our own server — unless one is already running behind server.lock (then the banner offers
    /// Adopt / Stop it: never a second server on the same port, never a second model in memory).
    /// `eager`: load the model at once whatever idle.load_on_start says (the relaunch after an update).
    func start(lazy: Bool = false, eager: Bool = false) {
        guard !serverAlive, process == nil, !startInFlight else { return }
        guard !updates.holdsServer else {
            toast = "An update is running — the server starts again when it finishes."
            return
        }
        startInFlight = true
        Task {
            defer { startInFlight = false }
            let v = await scanForOrphan(userInitiated: false)
            guard !Self.blocksStart(v) else {
                toast = "Another NemoEngine server is running — adopt it or stop it first."
                return
            }
            guard !serverAlive, process == nil else { return }
            spawn(lazy: lazy, eager: eager)
        }
    }

    private func spawn(lazy: Bool, eager: Bool = false) {
        machine.apply(.dismissError)
        // inline validation before start, with the trial bind
        let pre = Validator.validate(config, context: ValidationContext(
            portIsFree: { h, p in PortProbe.isFree(host: h, port: p) }, apiKeyPresent: apiKeyPresent))
        if let e = pre.errors.first {
            machine.apply(.startRequested)
            machine.apply(.invalidConfig(e.message))
            if e.key == "network.port", e.message.contains("in use") {
                portOwner = PortProbe.owner(port: config.network.port)
                machine.apply(.process(.exited(ServerExit(status: 3, uncaughtSignal: false, summary: nil))))
                notify(.portBusy, "Port \(config.network.port) is in use", portOwner ?? "Another process holds the port.")
            } else if e.key == "model.weights_dir" {
                machine.apply(.process(.exited(ServerExit(status: 1, uncaughtSignal: false, summary: ServerSummary(
                    status: "error", cmd: "serve", exitCode: 1, error: e.message, signal: nil, phase: nil, raw: .null)))))
            }
            issues = pre
            return
        }
        let env = ProcessInfo.processInfo.environment
        let bundle: URL? = Bundle.main.bundleURL.pathExtension == "app" ? Bundle.main.bundleURL : nil
        guard let eng = EngineLocator.resolve(enginePath: config.app.enginePath, bundleURL: bundle, environment: env) else {
            machine.apply(.startRequested)
            machine.apply(.engineMissing(config.app.enginePath.isEmpty
                ? "No engine binary: not in the app bundle and NEMO_ENGINE_BIN is not set"
                : "Engine not found: \(config.app.enginePath)"))
            return
        }
        engine = eng
        // the server reads the same document the GUI shows
        let doc = ConfigDocument(config: config, raw: rawDoc)
        do {
            try store.save(doc)
            rawDoc = doc.json
        } catch {
            machine.apply(.startRequested)
            machine.apply(.spawnFailed("Cannot write config.json: \(error.localizedDescription)"))
            return
        }
        LogFiles.prune(retentionDays: config.app.logRetentionDays)
        logFileURL = try? LogFiles.newLogURL()
        var extra: [String] = []
        if lazy { extra += ["--load-on-start", "lazy"] } else if eager { extra += ["--load-on-start", "eager"] }
        let argv: [String]
        do {
            argv = try EngineArgs.build(config, configPath: store.url.path, kernelsDir: eng.kernelsDir,
                                        logFile: logFileURL?.path, extra: extra)
        } catch {
            machine.apply(.startRequested)
            machine.apply(.spawnFailed("\(error)"))
            return
        }
        adminToken = makeAdminToken()
        connectedToken = adminToken
        adoptedInfo = nil
        unloadCause = nil
        let key = config.network.apiKeyEnabled ? secrets.read() : nil
        let p = ServerProcess(executable: eng.url, arguments: argv,
                              environment: EngineArgs.environment(base: env, adminToken: adminToken, apiKey: key))
        machine.apply(.startRequested)
        status = nil
        lastExit = nil
        portOwner = nil
        pendingReload = []
        pendingRestart = []
        applyErrors = []
        notifiedClamp = false
        unresponsive = false
        appendLog("starting \(eng.url.path) " + argv.joined(separator: " "), level: .info)
        do {
            try p.start()
        } catch {
            machine.apply(.spawnFailed("\(error)"))
            return
        }
        process = p
        processTask = Task { [weak self] in
            for await e in p.events {
                guard let self else { return }
                self.handle(e, from: p)
            }
        }
    }

    func stop() async {
        guard let p = process else {
            machine.apply(.stopRequested)
            return
        }
        machine.apply(.stopRequested)
        _ = await p.terminate(grace: 10)
        await processTask?.value
    }

    func restart() {
        Task {
            await stop()
            start()
        }
    }

    func load() { adminCall("load") { try await $0.load() } }
    func unload(force: Bool = false) { adminCall("unload") { try await $0.unload(force: force) } }
    func cancelRequest() { adminCall("cancel") { try await $0.cancel() } }
    func resetCache() { adminCall("reset-cache") { try await $0.resetCache() } }

    /// "Reload to apply": unload (snapshot saved) then load with the pending reload-tier settings.
    func reloadToApply() {
        guard let c = client else { return }
        Task {
            do {
                if phase.isModelLoaded { try await c.unload(force: false) }
                for _ in 0..<200 {
                    if case .unloaded = phase { break }
                    try await Task.sleep(nanoseconds: 50_000_000)
                }
                try await c.load()
                pendingReload = []
            } catch {
                toast = "Reload failed: \(error)"
            }
        }
    }

    func applyRestart() {
        pendingRestart = []
        restart()
    }

    func useNextFreePort() {
        guard let p = PortProbe.nextFree(after: config.network.port, host: config.network.host) else {
            toast = "No free port found near \(config.network.port)"
            return
        }
        config.network.port = p   // every snippet follows
        machine.apply(.dismissError)
        Task {
            await saveAndApply()
            start()
        }
    }

    func dismissError() { machine.apply(.dismissError) }

    @discardableResult
    func chooseWeightsFolder() -> Bool {
        let p = NSOpenPanel()
        p.canChooseDirectories = true
        p.canChooseFiles = false
        p.allowsMultipleSelection = false
        p.prompt = "Use Folder"
        p.message = "Choose the folder with dense.bin, experts.bin, manifest.json, params.json and tekken.json"
        p.directoryURL = URL(fileURLWithPath: expandTilde(config.model.weightsDir)).deletingLastPathComponent()
        guard p.runModal() == .OK, let u = p.url else { return false }
        let home = NSHomeDirectory()
        config.model.weightsDir = u.path.hasPrefix(home + "/") ? "~" + u.path.dropFirst(home.count) : u.path
        return true
    }

    func chooseEngine() {
        let p = NSOpenPanel()
        p.canChooseFiles = true
        p.canChooseDirectories = false
        p.message = "Choose a nemo engine binary (build/nemo)"
        if p.runModal() == .OK, let u = p.url { config.app.enginePath = u.path }
    }

    func performFix(_ f: FaultFix) {
        switch f {
        case .useNextFreePort: useNextFreePort()
        case .chooseWeights:
            let chosen = chooseWeightsFolder()
            if serverAlive { if chosen { restart() } } else { machine.apply(.dismissError) }
        case .retry:
            // a failed load: the server still listens, /admin/load retries; otherwise spawn again
            if serverAlive { load() } else { start() }
        case .restart:
            machine.apply(.dismissError)
            restart()
        case .showLog: NotificationCenter.default.post(name: .nemoShowTab, object: "logs")
        case .openSettings: NotificationCenter.default.post(name: .nemoShowTab, object: "advanced")
        case .chooseEngine:
            chooseEngine()
            machine.apply(.dismissError)
        }
    }

    /// App quit (design §10.4): stop the server gracefully (snapshot saved), then exit. This includes an
    /// adopted server: once adopted it is supervised exactly like our own child.
    func shutdownForQuit() async {
        if serverAlive { await stop() }
    }

    // MARK: - orphan adoption (server.lock)

    /// A live or unresponsive server holds the lock: our own start must wait for Adopt / Stop it.
    static func blocksStart(_ v: OrphanVerdict) -> Bool {
        switch v {
        case .alive, .unresponsive: return true
        default: return false
        }
    }

    /// Reads server.lock (removing a stale one) and shows the banner for a live server this app does not
    /// supervise. Also the "Scan for orphaned server" action.
    @discardableResult
    func scanForOrphan(userInitiated: Bool) async -> OrphanVerdict {
        let own = Set([process?.pid].compactMap { $0 })
        let v = await serverLock.scan(ownPids: own)
        switch v {
        case .none:
            orphan = nil
            if userInitiated { toast = "No other NemoEngine server found." }
        case .stale(_, let why):
            orphan = nil
            appendLog("removed a stale server.lock: \(why)", level: .info)
            if userInitiated { toast = "Removed a stale server.lock (\(why))." }
        case .alive(let o):
            orphan = v
            appendLog("found a running NemoEngine server: pid \(o.pid), port \(o.port), state \(o.state)"
                      + (o.adoptable ? "" : " — cannot adopt: \(o.note ?? "?")"), level: .info)
        case .unresponsive(_, let why):
            orphan = v
            appendLog("server.lock: \(why)", level: .warn)
        case .indeterminate(let why):
            orphan = nil
            appendLog("server.lock: \(why)", level: .warn)
            if userInitiated { toast = why }
        }
        return v
    }

    /// Attach to the orphan: its host/port/admin token from the lock; from now on load/unload/stop/quit
    /// work on it as on our own child.
    func adoptOrphan() {
        guard case .alive(let o)? = orphan, o.adoptable, process == nil, !serverAlive else { return }
        let h = AdoptedServer(info: o.info, lockURL: serverLock.url)
        orphan = nil
        launchStartDeferred = nil
        adoptedInfo = o.info
        engine = nil
        logFileURL = nil
        status = nil
        lastExit = nil
        portOwner = nil
        pendingReload = []
        pendingRestart = []
        applyErrors = []
        notifiedClamp = false
        unresponsive = false
        unloadCause = nil
        connectedToken = o.info.adminToken
        var what = "adopted the running server: pid \(o.pid) on \(o.host):\(o.port)"
        if let v = o.info.version { what += ", version \(v)" }
        if let t = o.info.startedAt { what += ", started \(t.formatted(date: .abbreviated, time: .standard))" }
        appendLog(what, level: .info)
        machine.apply(.startRequested)
        process = h
        processTask = Task { [weak self] in
            for await e in h.events {
                guard let self else { return }
                self.handle(e, from: h)
            }
        }
        h.start()
    }

    /// "Stop it": a graceful stop of the orphan (POST /admin/shutdown with its token when it accepts it, else
    /// SIGTERM; SIGKILL after 10 s), then a re-scan. A start held back at launch follows.
    func stopOrphan() {
        guard let v = orphan, !orphanBusy else { return }
        let info: ServerLockInfo
        var viaAdmin = false
        switch v {
        case .alive(let o):
            info = o.info
            viaAdmin = o.adoptable
        case .unresponsive(let i, _):
            info = i
        default: return
        }
        orphanBusy = true
        appendLog("stopping the other server (pid \(info.pid), port \(info.port))", level: .info)
        Task {
            var sent = false
            if viaAdmin, let t = info.adminToken {
                sent = (try? await AdminClient(port: info.port, adminToken: t).shutdown()) != nil
            }
            let gone = await OrphanStopper.stop(pid: info.pid, signalFirst: !sent, grace: 10)
            orphanBusy = false
            if gone {
                appendLog("the other server (pid \(info.pid)) stopped", level: .info)
                orphan = nil
                await scanForOrphan(userInitiated: false)
                if orphan == nil, let lazy = launchStartDeferred {
                    launchStartDeferred = nil
                    start(lazy: lazy)
                }
            } else {
                toast = "Could not stop pid \(info.pid) (not running or not a NemoEngine server)."
                await scanForOrphan(userInitiated: false)
            }
        }
    }

    func dismissOrphan() { orphan = nil }

    // MARK: - process + admin plumbing

    private func handle(_ e: ServerEvent, from p: any ServerHandle) {
        guard p === process else { return }
        let before = phase
        machine.apply(.process(e))
        switch e {
        case .listening(_, let port, _):
            connect(port: port)
        case .state(let s):
            if s == "loading" { loadStartedAt = Date() }
        case .stdout(let l):
            appendLog(l, level: nil, source: .stdout)
        case .stderr(let l):
            appendLog(l, level: nil, source: .stderr)
        case .exited(let x):
            lastExit = x
            disconnect()
            process = nil
            let wasAdopted = adoptedInfo != nil
            adoptedInfo = nil
            unloadCause = nil
            appendLog((wasAdopted ? "adopted server " : "server ") + "\(x) — \(x.reason)", level: x.kind == .ok ? .info : .error)
            // another server may hold the port / the lock: offer Adopt / Stop it
            if x.kind == .portInUse || (x.summary?.error ?? "").contains("server.lock") {
                Task { await self.scanForOrphan(userInitiated: false) }
            }
            if case .error(let f) = phase {
                switch f.kind {
                case .portBusy:
                    portOwner = PortProbe.owner(port: config.network.port)
                    notify(.portBusy, "Port \(config.network.port) is in use", portOwner ?? f.message)
                case .crash, .exited:
                    notify(.crash, "NemoEngine server stopped unexpectedly", f.message)
                case .weightsMissing, .loadFailed:
                    notify(.loadFailed, "NemoEngine could not load the model", f.message)
                default: break
                }
            }
        case .spawned: break
        }
        noteTransition(from: before)
    }

    private func noteTransition(from before: ServerPhase) {
        if before != phase {
            NSAccessibility.post(element: NSApp as Any, notification: .announcementRequested,
                                 userInfo: [.announcement: phase.accessibilityLabel, .priority: NSAccessibilityPriorityLevel.medium.rawValue])
        }
        if case .loading = before, phase.isModelLoaded, let t0 = loadStartedAt {
            lastLoadSeconds = Date().timeIntervalSince(t0)
            UserDefaults.standard.set(lastLoadSeconds, forKey: "lastLoadSeconds")
            loadStartedAt = nil
        }
        if case .loading = phase, loadStartedAt == nil { loadStartedAt = Date() }
        let wasLoaded: Bool
        switch before {
        case .ready, .busy, .unloading: wasLoaded = true
        default: wasLoaded = false
        }
        if case .unloaded(let r) = phase, wasLoaded {
            let next = autoload ? "It reloads on the next request." : "Load it from the NemoEngine menu."
            if unloadCause == .memoryPressure || r == "pressure" {   // ours, or the server's own (perf2-pressure-guard)
                notify(.idleUnload, "Model unloaded: memory pressure", next)
            } else if r == "idle" {
                notify(.idleUnload, "Model unloaded after idle", next)
            }
        }
        switch phase {
        case .loading, .ready, .busy, .stopped, .starting: unloadCause = nil
        default: break
        }
        // a critical memory-pressure event deferred by a running request: decide again on every event / poll
        // while ready (the first `ready` may still carry the finished request in the last status)
        if pressureRecheck, case .ready = phase {
            memoryPressureChanged(memoryPressureLevel)
        }
        // a failed load on a live server: notify once on entering error (the message refines later)
        if case .error(let f) = phase, serverAlive, f.kind == .loadFailed || f.kind == .weightsMissing {
            if case .error = before {} else { notify(.loadFailed, "NemoEngine could not load the model", f.message) }
        }
    }

    private func connect(port: Int) {
        let c = AdminClient(port: port, adminToken: connectedToken ?? adminToken,
                            apiKey: config.network.apiKeyEnabled ? secrets.read() : nil)
        client = c
        missedPolls = 0
        eventsTask = Task { [weak self] in
            // backfill the ring, then follow the live stream (reconnect while the process lives)
            if let lines = try? await c.logs(tail: 200) {
                for l in lines { self?.appendServerLine(l) }
            }
            while !Task.isCancelled {
                do {
                    for try await ev in c.events() {
                        guard let self else { return }
                        self.handleAdminEvent(ev)
                    }
                } catch {}
                try? await Task.sleep(nanoseconds: 1_000_000_000)
            }
        }
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                do {
                    let s = try await c.status()
                    guard let self else { return }
                    self.missedPolls = 0
                    self.unresponsive = false
                    self.handleStatus(s)
                } catch {
                    guard let self else { return }
                    self.missedPolls += 1
                    // three missed polls with a live pid → badge; never auto-kill (§2)
                    if self.missedPolls >= 3, self.process?.isRunning == true { self.unresponsive = true }
                }
                try? await Task.sleep(nanoseconds: 1_000_000_000)
            }
        }
    }

    private func disconnect() {
        eventsTask?.cancel()
        pollTask?.cancel()
        eventsTask = nil
        pollTask = nil
        client = nil
        status = nil
        unresponsive = false
    }

    private func handleStatus(_ s: AdminStatus) {
        let before = phase
        status = s
        machine.apply(.status(s))
        if let r = s.configPending?.needsReload {
            let caps = ServerCapabilities(status: s)
            pendingReload = ConfigTiers.reload(r, caps: caps)
            let restart = ConfigTiers.restart(needsRestart: [], needsReload: r, caps: caps)
            if !restart.isEmpty { pendingRestart = Array(Set(pendingRestart + restart)).sorted() }
        }
        if s.memory?.arenaClamped == true, !notifiedClamp {
            notifiedClamp = true
            let cap = s.memory?.arenaCapacity.map { Format.gib($0) } ?? "?"
            notify(.clamped, "Arena clamped to \(cap)", "The engine's memory guard reduced the expert arena.")
        }
        if s.memory?.arenaClamped != true { notifiedClamp = false }
        noteTransition(from: before)
    }

    private func handleAdminEvent(_ ev: AdminEvent) {
        let before = phase
        machine.apply(.adminEvent(ev))
        switch ev.type {
        case "log", "warn": appendServerLine(ev.data)
        case "request_end": lastRequest = RequestSummary(event: ev)
        default: break
        }
        noteTransition(from: before)
    }

    private func adminCall(_ what: String, _ f: @escaping @Sendable (AdminClient) async throws -> Void) {
        guard let c = client else {
            toast = "The server is not running"
            return
        }
        Task {
            do { try await f(c) } catch { toast = "\(what): \(error)" }
        }
    }

    // MARK: - logs

    private func appendServerLine(_ v: JSONValue) {
        let key = v.serialized(pretty: false)
        logs.append({ LogEntry.fromJSON(v, source: .server, id: $0) }, dedupeKey: key)
    }

    func appendLog(_ line: String, level: LogEntry.Level?, source: LogEntry.Source = .app) {
        logs.append { id in
            let e = LogEntry.parse(line, source: source, id: id)
            guard let lv = level else { return e }
            return LogEntry(id: e.id, date: e.date, level: lv, source: e.source, text: e.text)
        }
    }

    func clearLogs() { logs.clear() }

    func revealLogs() {
        if let u = logFileURL, FileManager.default.fileExists(atPath: u.path) {
            NSWorkspace.shared.activateFileViewerSelecting([u])
        } else {
            try? FileManager.default.createDirectory(at: LogFiles.directory, withIntermediateDirectories: true)
            NSWorkspace.shared.open(LogFiles.directory)
        }
    }

    // MARK: - Clients "Test"

    func test(_ kind: ClientCard.Test) async -> TestResult {
        let key = config.network.apiKeyEnabled ? secrets.read() : nil
        let c = client ?? AdminClient(port: port, adminToken: "", apiKey: key)
        switch kind {
        case .openAIChat: return await c.testChat()
        case .anthropicMessages: return await c.testMessages()
        case .models: return await c.testModels()
        }
    }

    // MARK: - launch at login, notifications, memory pressure

    var launchAtLoginStatus: String {
        switch SMAppService.mainApp.status {
        case .enabled: return "enabled"
        case .notRegistered: return "off"
        case .requiresApproval: return "needs approval in System Settings → Login Items"
        case .notFound: return "unavailable (run the built NemoEngine.app)"
        @unknown default: return "unknown"
        }
    }

    private func applyLaunchAtLogin() {
        do {
            if config.app.launchAtLogin {
                if SMAppService.mainApp.status != .enabled { try SMAppService.mainApp.register() }
            } else if SMAppService.mainApp.status == .enabled {
                try SMAppService.mainApp.unregister()
            }
        } catch {
            toast = "Launch at login: \(error.localizedDescription)"
        }
    }

    enum NoteKind { case crash, loadFailed, portBusy, clamped, idleUnload, update }

    /// §11: "update available" (automatic checks only, once per update; UpdatePresentation decides).
    func notifyUpdate(_ i: UpdateInfo) {
        notify(.update, "NemoEngine update available", i.summary + (i.headline.map { ": \($0)" } ?? "")
               + " — open NemoEngine → Check for Updates…")
    }

    private func notify(_ kind: NoteKind, _ title: String, _ body: String) {
        let n = config.app.notifications
        let on: Bool
        switch kind {
        case .crash: on = n.crash
        case .loadFailed: on = n.loadFailed
        case .portBusy: on = n.portBusy
        case .clamped: on = n.clamped
        case .idleUnload: on = n.idleUnload
        case .update: on = config.app.updates.check != .off
        }
        guard on, Bundle.main.bundleIdentifier != nil, Bundle.main.bundleURL.pathExtension == "app" else { return }
        Task {
            let center = UNUserNotificationCenter.current()
            guard (try? await center.requestAuthorization(options: [.alert, .sound])) == true else { return }
            let c = UNMutableNotificationContent()
            c.title = title
            c.body = body
            try? await center.add(UNNotificationRequest(identifier: UUID().uuidString, content: c, trigger: nil))
        }
    }

    /// §3: watch the system memory pressure; on `.critical` (MemoryPressurePolicy) unload a loaded, idle model
    /// early. `.warning` is only logged.
    private func startMemoryPressureWatch() {
        let src = DispatchSource.makeMemoryPressureSource(eventMask: [.normal, .warning, .critical], queue: .main)
        src.setEventHandler { [weak self, weak src] in
            guard let ev = src?.data else { return }
            MainActor.assumeIsolated {
                self?.memoryPressureChanged(MemoryPressureLevel(ev))
            }
        }
        src.resume()
        memoryPressure = src
    }

    func memoryPressureChanged(_ level: MemoryPressureLevel, now: Date = Date()) {
        let before = memoryPressureLevel
        memoryPressureLevel = level
        if level != before { appendLog("system memory pressure: \(level)", level: level == .critical ? .warn : .info) }
        let action = MemoryPressurePolicy.decide(level: level, enabled: config.idle.onMemoryPressure, phase: phase,
                                                 processAlive: serverAlive, status: status,
                                                 lastUnloadRequest: lastPressureUnload, now: now)
        pressureRecheck = false
        switch action {
        case .later(let why):
            pressureRecheck = true
            if level != before { appendLog("critical memory pressure: unload deferred — \(why)", level: .info) }
        case .ignore(let why):
            if level == .critical { appendLog("critical memory pressure: model kept — \(why)", level: .info) }
        case .unload:
            guard let c = client else { return }
            lastPressureUnload = now
            unloadCause = .memoryPressure   // before the request: the `unloaded` event may arrive first
            appendLog("critical memory pressure: unloading the idle model (reason: memory pressure)", level: .warn)
            Task {
                do {
                    try await c.unload(force: false)   // 409 if a request slipped in: never mid-generation
                } catch {
                    if unloadCause == .memoryPressure, !phase.isUnloadedOrUnloading { unloadCause = nil }
                    appendLog("memory-pressure unload not done: \(error)", level: .info)
                }
            }
        }
    }
}

extension Notification.Name {
    static let nemoShowTab = Notification.Name("local.nemo.engine.showTab")
}
