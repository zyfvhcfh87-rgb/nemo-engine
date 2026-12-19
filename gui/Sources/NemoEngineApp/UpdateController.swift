import AppKit
import NemoKit
import Observation

/// In-app updates (design §11, P5; v1 = source-checkout mode only). Owns the check result, the
/// schedule (`app.updates.check`), the skip state (`app.updates.skipped_version`) and one
/// Update & Restart / Rebuild & Restart run. The logic lives in NemoKit (UpdateChecker,
/// UpdatePresentation, UpdateScheduler, SourceUpdater); this class only wires it to the app:
/// the server (stop / restart through AppModel), notifications, NSWorkspace relaunch.
@MainActor
@Observable
final class UpdateController {
    let build: BuildInfo
    @ObservationIgnored let defaults: UpdateDefaults
    @ObservationIgnored weak var app: AppModel?

    // check
    private(set) var checking = false
    private(set) var result: UpdateCheckResult?
    private(set) var checkedAt: Date?
    /// The calm line of the last manual check ("up to date", "could not check …").
    private(set) var message: String?
    var showSheet = false

    // source checkout + install
    private(set) var eligibility: SourceEligibility?
    private(set) var checkingEligibility = false
    private(set) var stage: InstallStage?
    private(set) var log = BuildLog(capacity: 3000)
    private(set) var outcome: InstallOutcome?
    /// Between "Stopping server…" and the relaunch (or the restore after a failure): nothing else may start
    /// the server while its binary is being rebuilt.
    private(set) var holdsServer = false
    var running: Bool { installTask != nil }

    @ObservationIgnored private var installTask: Task<Void, Never>?
    @ObservationIgnored private var eligibilityTask: Task<Void, Never>?
    @ObservationIgnored private var timer: Task<Void, Never>?
    /// "Check for Updates…" while an automatic check is in flight: its result is presented as manual.
    @ObservationIgnored private var manualWaiting = false
    /// The app is quitting: a cancelled install must not start the server again.
    @ObservationIgnored private var quitting = false

    init(build: BuildInfo = .main, defaults: UpdateDefaults = UpdateDefaults()) {
        self.build = build
        self.defaults = defaults
    }

    private var settings: NemoConfig.Updates { app?.config.app.updates ?? NemoConfig.Updates() }

    // MARK: - derived

    /// The Dashboard / menu badge: an available update that was not skipped.
    var badge: String? {
        guard let r = result else { return nil }
        return UpdatePresentation.make(r, trigger: .automatic, skippedVersion: settings.skippedVersion, build: build).badge
    }

    var isDevBuild: Bool { build.isDevBuild(channel: settings.channel) }

    /// The available update in the last result (shown even when skipped: "Check for Updates…" keeps it).
    var available: UpdateInfo? { result?.info }

    var currentSkipped: Bool {
        guard let i = available else { return false }
        return UpdatePresentation.isSkipped(i, skippedVersion: settings.skippedVersion)
    }

    /// "Rebuild & Restart": the checkout is at origin/main but unbuilt (after a failed build too).
    var canRebuild: Bool {
        if case .upToDate(_, true)? = eligibility { return true }
        if case .failed(_, _, _, true)? = outcome { return true }
        if case .cancelled(true)? = outcome { return true }
        return false
    }

    var canUpdate: Bool { eligibility?.plan != nil }

    var versionLine: String {
        let v = build.version.isEmpty ? "dev" : build.version
        return build.commit.isEmpty ? v : "\(v) · commit \(build.commit)"
    }

    var lastCheckedLine: String? {
        guard let t = checkedAt ?? defaults.lastCheckAt else { return nil }
        return "Last checked \(t.formatted(date: .abbreviated, time: .shortened))"
    }

    // MARK: - schedule

    /// Launch: the automatic check runs in the background a few seconds after startup (never blocking it);
    /// `daily` keeps a 1 h timer that re-checks once the last successful check is ≥ 24 h old.
    func startSchedule() {
        timer?.cancel()
        timer = Task { [weak self] in
            try? await Task.sleep(nanoseconds: UInt64(UpdateScheduler.launchDelay * 1e9))
            guard let self, !Task.isCancelled else { return }
            if self.scheduler.dueAtLaunch() { self.check(.automatic) }
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: UInt64(UpdateScheduler.tick * 1e9))
                guard !Task.isCancelled else { return }
                if self.scheduler.dueOnTick() { self.check(.automatic) }
            }
        }
    }

    private var scheduler: UpdateScheduler { UpdateScheduler(mode: settings.check, store: defaults) }

    // MARK: - check

    /// `.manual` = "Check for Updates…": opens the sheet, shows errors calmly, re-reads the checkout.
    /// `.automatic`: silent unless something new is available (badge + one notification per update).
    func check(_ trigger: UpdateTrigger) {
        if trigger == .manual {
            showSheet = true
            message = nil
            manualWaiting = true
            if !running { outcome = nil }
        }
        guard !checking else { return }
        checking = true
        let checker = UpdateChecker(build: build, channel: settings.channel)
        let sched = scheduler
        Task { [weak self] in
            let r = await checker.check()
            guard let self else { return }
            self.checking = false
            sched.record(r)
            let trigger: UpdateTrigger = self.manualWaiting ? .manual : .automatic
            self.manualWaiting = false
            if trigger == .automatic, case .error(let m) = r {
                self.app?.appendLog("update check failed (silent): \(m)", level: .debug)
                return
            }
            self.result = r
            self.checkedAt = Date()
            let p = UpdatePresentation.make(r, trigger: trigger, skippedVersion: self.settings.skippedVersion, build: self.build,
                                            alreadyNotifiedKey: self.defaults.notifiedKey)
            if trigger == .manual {
                self.message = p.message
                self.refreshEligibility()
            }
            if let i = r.info {
                self.app?.appendLog("update available: \(i.summary) (\(i.key))" + (p.skipped ? " — skipped" : ""), level: .info)
            }
            if p.notify, let i = r.info {
                self.defaults.notifiedKey = i.key
                self.app?.notifyUpdate(i)
            }
        }
    }

    /// Re-reads the source checkout (git status / branch / origin, `git fetch origin main`).
    func refreshEligibility() {
        guard !running else { return }
        eligibilityTask?.cancel()
        checkingEligibility = true
        let updater = SourceUpdater(build: build)
        eligibilityTask = Task { [weak self] in
            let e = await updater.eligibility(fetch: updater.build.isSourceBuild)
            guard let self, !Task.isCancelled else { return }
            self.eligibility = e
            self.checkingEligibility = false
        }
    }

    // MARK: - skip

    func skipCurrent() {
        guard let i = available else { return }
        app?.config.app.updates.skippedVersion = i.key
    }

    func clearSkip() { app?.config.app.updates.skippedVersion = nil }

    // MARK: - install

    func install(_ mode: InstallMode) {
        guard !running, let app else { return }
        outcome = nil
        log = BuildLog(capacity: 3000)
        stage = .checking
        let updater = SourceUpdater(build: build)
        let hooks = InstallHooks(
            captureServerIntent: { @MainActor [weak app] in
                guard let app else { return .none }
                return RelaunchMarker.intent(phase: app.phase, processAlive: app.serverAlive)
            },
            stopServer: { @MainActor [weak self, weak app] in
                self?.holdsServer = true
                if app?.serverAlive == true { await app?.stop() }
            },
            restoreServer: { @MainActor [weak self, weak app] intent in
                self?.holdsServer = false
                if self?.quitting != true { app?.restoreServer(intent) }
            },
            relaunch: { @MainActor [weak self] url, marker in
                try await self?.relaunch(url, marker)
            })
        app.appendLog("update: \(mode == .update ? "Update & Restart" : "Rebuild & Restart") in \(build.sourceRoot)", level: .info)
        // progress arrives on runner threads: one ordered stream into the main actor
        let (events, sink) = AsyncStream.makeStream(of: InstallEvent.self)
        let consumer = Task { [weak self] in
            for await ev in events { self?.apply(ev) }
        }
        installTask = Task { [weak self] in
            let out = await updater.install(mode, hooks: hooks) { sink.yield($0) }
            sink.finish()
            await consumer.value
            guard let self else { return }
            self.outcome = out
            self.installTask = nil
            switch out {
            case .relaunched: break
            default:
                self.stage = nil
                self.holdsServer = false
                self.app?.appendLog("update: \(Self.describe(out))", level: .warn)
                self.refreshEligibility()
            }
        }
    }

    func cancelInstall() { installTask?.cancel() }

    private func apply(_ ev: InstallEvent) {
        switch ev {
        case .stage(let s): stage = s
        case .line(let l): log.append(l)
        }
    }

    /// Persist the marker, open the rebuilt bundle as a new instance (it waits for this pid to exit before
    /// its single-instance check), quit.
    private func relaunch(_ url: URL, _ marker: RelaunchMarker) async throws {
        defaults.setRelaunchMarker(marker)
        let cfg = NSWorkspace.OpenConfiguration()
        cfg.createsNewApplicationInstance = true
        cfg.arguments = [RelaunchArgs.flag, String(ProcessInfo.processInfo.processIdentifier)]
        do {
            _ = try await NSWorkspace.shared.openApplication(at: url, configuration: cfg)
        } catch {
            defaults.setRelaunchMarker(nil)
            throw error
        }
        app?.appendLog("update: opened \(url.path); quitting this instance", level: .info)
        Task { @MainActor in
            try? await Task.sleep(nanoseconds: 300_000_000)
            NSApp.terminate(nil)   // the server is already stopped: terminates at once
        }
    }

    /// Quit while an update runs: stop the build (its process group) first.
    func cancelForQuit() async {
        quitting = true
        timer?.cancel()
        guard let t = installTask else { return }
        t.cancel()
        _ = await t.value
    }

    func consumeRelaunchMarker() -> RelaunchMarker? { defaults.consumeRelaunchMarker() }

    static func describe(_ o: InstallOutcome) -> String {
        switch o {
        case .relaunched(let app, let c): return "relaunching \(app) at \(c)"
        case .refused(let m): return "refused — \(m)"
        case .failed(let s, let m, _, _): return "\(s.rawValue) failed — \(m)"
        case .cancelled: return "cancelled"
        }
    }
}
