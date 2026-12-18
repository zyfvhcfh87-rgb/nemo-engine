import AppKit
import NemoKit
import Observation
import ServiceManagement
import SwiftUI
import UserNotifications

/// The app's single source of truth (design §1/§2/§6): config (config.json + Keychain), the
/// server process, the admin connection (/admin/events + 1 Hz /admin/status poll), logs, and the
/// §1 state machine (NemoKit.ServerMachine).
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

    @ObservationIgnored private var process: ServerProcess?
    @ObservationIgnored private var client: AdminClient?
    @ObservationIgnored private var adminToken = makeAdminToken()
    @ObservationIgnored private var processTask: Task<Void, Never>?
    @ObservationIgnored private var eventsTask: Task<Void, Never>?
    @ObservationIgnored private var pollTask: Task<Void, Never>?
    @ObservationIgnored private var applyTask: Task<Void, Never>?
    @ObservationIgnored private var missedPolls = 0
    @ObservationIgnored private var notifiedClamp = false
    @ObservationIgnored private var memoryPressure: DispatchSourceMemoryPressure?
    private(set) var launchedAtLogin = false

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
    }

    /// Called once the app finished launching: start the server if the setting says so. A login
    /// launch always starts it lazy (§1: 30 GB are not claimed at login).
    func didFinishLaunching(launchedAtLogin login: Bool) {
        launchedAtLogin = login
        guard config.app.startServerOnLaunch else { return }
        start(lazy: login)   // otherwise idle.load_on_start (config.json) decides
    }

    // MARK: - derived

    var bundleVersion: String {
        let v = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "dev"
        let c = Bundle.main.object(forInfoDictionaryKey: "NemoBuildCommit") as? String ?? "source"
        return "\(v) (\(c))"
    }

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
    var estimate: MemoryEstimate { estimator.estimate(ctx: config.model.ctx, arena: config.model.arenaMB) }

    /// Seconds until the idle unload, when the server schedules one (P4: status.idle.unload_at).
    func idleRemaining(now: Date = Date()) -> Double? {
        guard phase == .ready, let at = status?.idle?.unloadAt else { return nil }
        return max(0, at.timeIntervalSince(now))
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
                pendingReload = Array(Set(pendingReload + r.engineReloadKeys)).sorted()
                pendingRestart = Array(Set(pendingRestart + r.engineRestartKeys)).sorted()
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

    func start(lazy: Bool = false) {
        guard !serverAlive, process == nil else { return }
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
        if lazy { extra += ["--load-on-start", "lazy"] }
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

    /// App quit (design §10.4): stop the server gracefully (snapshot saved), then exit.
    func shutdownForQuit() async {
        if serverAlive { await stop() }
    }

    // MARK: - process + admin plumbing

    private func handle(_ e: ServerEvent, from p: ServerProcess) {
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
            appendLog("server \(x) — \(x.reason)", level: x.kind == .ok ? .info : .error)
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
        if case .unloaded(let r) = phase, r == "idle", before != phase {
            notify(.idleUnload, "Model unloaded after idle", "It reloads on the next request.")
        }
        // a failed load on a live server: notify once on entering error (the message refines later)
        if case .error(let f) = phase, serverAlive, f.kind == .loadFailed || f.kind == .weightsMissing {
            if case .error = before {} else { notify(.loadFailed, "NemoEngine could not load the model", f.message) }
        }
    }

    private func connect(port: Int) {
        let c = AdminClient(port: port, adminToken: adminToken, apiKey: config.network.apiKeyEnabled ? secrets.read() : nil)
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
            pendingReload = ConfigTiers.reload(r)
            let restart = ConfigTiers.restart(needsRestart: [], needsReload: r)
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

    enum NoteKind { case crash, loadFailed, portBusy, clamped, idleUnload }

    private func notify(_ kind: NoteKind, _ title: String, _ body: String) {
        let n = config.app.notifications
        let on: Bool
        switch kind {
        case .crash: on = n.crash
        case .loadFailed: on = n.loadFailed
        case .portBusy: on = n.portBusy
        case .clamped: on = n.clamped
        case .idleUnload: on = n.idleUnload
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

    /// §3: on critical memory pressure, unload an idle (ready, not busy) model early.
    private func startMemoryPressureWatch() {
        let src = DispatchSource.makeMemoryPressureSource(eventMask: .critical, queue: .main)
        src.setEventHandler { [weak self] in
            MainActor.assumeIsolated {
                guard let self, self.config.idle.onMemoryPressure, self.phase == .ready else { return }
                self.appendLog("critical memory pressure: unloading the idle model", level: .warn)
                self.unload()
            }
        }
        src.resume()
        memoryPressure = src
    }
}

extension Notification.Name {
    static let nemoShowTab = Notification.Name("local.nemo.engine.showTab")
}
