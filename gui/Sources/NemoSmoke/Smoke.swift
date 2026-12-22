import Darwin
import Foundation
import NemoKit

// Headless GUI smoke (tests/gui_smoke.sh): drives NemoKit.ServerProcess + AdminClient + the §1
// state machine against `nemo serve` on SYNTHETIC models written by build/diag_synth. Nothing
// here opens weights/**, the real tekken.json / params.json / manifest.json or ~/Downloads/**,
// and the warm-start snapshot is always off (the CLI's shared snapshot file is never touched).
//
// usage: nemo-gui-smoke --nemo build/nemo --model <cpu synth dir> --scratch <dir>
//                       [--app build/NemoEngine.app --metal-model <metal synth dir>]

struct Args {
    var nemo = ""
    var model = ""
    var scratch = ""
    var app: String?
    var metalModel: String?

    static func parse() -> Args {
        var a = Args()
        var it = CommandLine.arguments.dropFirst().makeIterator()
        while let k = it.next() {
            let v = it.next() ?? ""
            switch k {
            case "--nemo": a.nemo = v
            case "--model": a.model = v
            case "--scratch": a.scratch = v
            case "--app": a.app = v
            case "--metal-model": a.metalModel = v
            default:
                FileHandle.standardError.write(Data("unknown option \(k)\n".utf8))
                exit(2)
            }
        }
        guard !a.nemo.isEmpty, !a.model.isEmpty, !a.scratch.isEmpty else {
            FileHandle.standardError.write(Data("usage: nemo-gui-smoke --nemo BIN --model DIR --scratch DIR [--app APP --metal-model DIR]\n".utf8))
            exit(2)
        }
        return a
    }
}

final class Checks: @unchecked Sendable {
    private let lock = NSLock()
    var n = 0
    var failed = 0
    func check(_ ok: Bool, _ what: @autoclosure () -> String) {
        lock.withLock {
            n += 1
            if !ok {
                failed += 1
                print("    CHECK FAILED: \(what())")
            }
        }
    }
}

let C = Checks()
func CHECK(_ ok: Bool, _ what: @autoclosure () -> String) { C.check(ok, what()) }

/// Consumes a server handle's events (own child or adopted) into the §1 state machine (what AppModel does).
final class Watch: @unchecked Sendable {
    private let lock = NSLock()
    private(set) var machine = ServerMachine()
    private(set) var events: [ServerEvent] = []
    private(set) var adminEvents: [AdminEvent] = []
    private var task: Task<Void, Never>?
    private var adminTask: Task<Void, Never>?

    init(_ p: any ServerHandle) {
        lock.withLock { machine.apply(.startRequested) }
        task = Task.detached { [weak self] in
            for await e in p.events { self?.feed(.process(e), raw: e) }
        }
    }

    private func feed(_ m: MachineEvent, raw: ServerEvent? = nil) {
        lock.withLock {
            machine.apply(m)
            if let r = raw { events.append(r) }
        }
    }

    func follow(_ c: AdminClient) {
        adminTask = Task.detached { [weak self] in
            do {
                for try await ev in c.events() {
                    self?.lock.withLock { self?.adminEvents.append(ev) }
                    self?.feed(.adminEvent(ev))
                }
            } catch {}
        }
    }

    func apply(_ m: MachineEvent) { feed(m) }
    var phase: ServerPhase { lock.withLock { machine.phase } }
    var processAlive: Bool { lock.withLock { machine.processAlive } }
    var isError: Bool { if case .error = phase { return true }; return false }
    var listen: ListenAddress? { lock.withLock { machine.listen } }
    var snapshot: [ServerEvent] { lock.withLock { events } }
    var admin: [AdminEvent] { lock.withLock { adminEvents } }

    func stopFollowing() { adminTask?.cancel() }

    @discardableResult
    func wait(_ what: String, timeout: Double = 60, _ pred: @escaping (Watch) -> Bool) async -> Bool {
        let t0 = Date()
        while Date().timeIntervalSince(t0) < timeout {
            if pred(self) { return true }
            try? await Task.sleep(nanoseconds: 20_000_000)
        }
        CHECK(false, "timed out waiting for \(what) (phase \(phase))")
        return false
    }
}

struct Smoke {
    let a: Args
    let token = makeAdminToken()

    func config(weights: String, backend: Backend = .cpu) -> NemoConfig {
        var c = NemoConfig()
        c.model.weightsDir = weights
        c.model.backend = backend
        c.model.ctx = 2048
        c.model.warmStart = false   // never write the shared arena snapshot
        c.app.logLevel = .info
        return c
    }

    /// Writes config.json and spawns `nemo serve` exactly as AppModel.start does.
    func spawn(_ name: String, _ c: NemoConfig, engine: URL? = nil, kernelsDir: String? = nil,
               extra: [String] = ["--port", "0", "--arena-mb", "1"]) throws -> (ServerProcess, Watch, URL) {
        let dir = URL(fileURLWithPath: a.scratch).appendingPathComponent(name)
        try? FileManager.default.removeItem(at: dir)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let store = ConfigStore(url: dir.appendingPathComponent("config.json"))
        try store.save(ConfigDocument(config: c))
        let log = dir.appendingPathComponent("engine.jsonl")
        let argv = try EngineArgs.build(c, configPath: store.url.path, kernelsDir: kernelsDir, logFile: log.path, extra: extra)
        var env = EngineArgs.environment(adminToken: token, apiKey: nil)
        // a P4 server keeps server.lock under ~/Library/Application Support/NemoEngine and takes the dev lock
        // ~/nemo-engine/.realrun.lockdir while loaded: give each smoke server its own HOME so it never touches
        // the user's (or a running app's) files, nor another case's lock
        let home = dir.appendingPathComponent("home")
        try FileManager.default.createDirectory(at: home, withIntermediateDirectories: true)
        env["HOME"] = home.path
        let p = ServerProcess(executable: engine ?? URL(fileURLWithPath: a.nemo), arguments: argv, environment: env)
        let w = Watch(p)
        try p.start()
        return (p, w, log)
    }

    // ---- 1. lifecycle: start → ready → status → events → 1-token chat → PUT config → unload/load → graceful stop
    func lifecycle() async throws {
        let c = config(weights: a.model)
        let pre = Validator.validate(c, context: ValidationContext(portIsFree: nil))
        CHECK(!pre.hasErrors, "synthetic config validates (\(pre))")
        let (p, w, log) = try spawn("lifecycle", c)
        defer { _ = p.signal(SIGKILL) }
        guard await w.wait("listening", { $0.listen != nil }) else { return }
        let port = w.listen!.port
        CHECK(port > 0, "listening line carries the bound port (\(port))")
        await w.wait("ready", { $0.phase == .ready || $0.isError })
        CHECK(w.phase == .ready, "state ready from the stdout lifecycle lines (\(w.phase))")
        let client = AdminClient(port: port, adminToken: token)
        let health = try await client.health()
        CHECK(health == "ready", "/health ready (\(health))")
        let s = try await client.status()
        w.apply(.status(s))
        CHECK(s.state == "ready" && s.model?.loaded == true, "/admin/status ready + loaded")
        CHECK(s.model?.ctx == 2048, "status ctx from config.json (\(String(describing: s.model?.ctx)))")
        CHECK(s.model?.backend == "cpu", "status backend cpu")
        let effective = try await client.config()
        CHECK(c.model.advanced.arenaRestorePct == 50 && s.model?.warm?.restorePct == 50
              && effective["model"]?["advanced"]?["arena_restore_pct"]?.intValue == 50,
              "GUI, running model and server config agree on half restore")
        CHECK(s.listen?.port == port, "status listen.port")
        // P1–P3: no timer, unload_at null. P4: a ready, idle model has unload_at ≈ now + 15 min (unix seconds).
        let caps = ServerCapabilities(status: s)
        print("    server capabilities: p4=\(caps.p4) (idle.timer \(s.idle?.timer ?? "nil"), dev_lock \(s.devLock == nil ? "absent" : "present"))")
        CHECK(s.idle?.minutes == 15, "status idle.minutes (\(String(describing: s.idle?.minutes)))")
        if caps.p4 {
            let r = IdleDisplay.remaining(unloadAt: s.idle?.unloadAt, phase: .ready, now: Date())
            CHECK(r.map { $0 > 14 * 60 && $0 <= 15 * 60 + 5 } == true, "P4: idle.unload_at ≈ now + 15 min (\(String(describing: r)))")
            CHECK(StatusText.line(phase: .ready, idle: s.idle, autoload: true, now: Date()).hasPrefix("Ready · unloads in 1"),
                  "P4: menu line shows the countdown")
            // contract 2: the server's own server.lock (under the HOME the smoke gave it)
            let lockURL = URL(fileURLWithPath: a.scratch)
                .appendingPathComponent("lifecycle/home/Library/Application Support/NemoEngine/server.lock")
            let own = ServerLock(url: lockURL)
            if case .parsed(let info, _) = own.read() {
                CHECK(info.pid == p.pid && info.port == port && info.adminToken == token,
                      "P4: server.lock carries this server's pid / port / admin token (pid \(info.pid), port \(info.port))")
                let mode = (try? FileManager.default.attributesOfItem(atPath: lockURL.path)[.posixPermissions] as? Int) ?? -1
                CHECK(mode == 0o600, "P4: server.lock mode 0600 (\(String(mode, radix: 8)))")
                CHECK(own.isHeld() == true, "P4: server.lock is flock-held while the server runs")
                let v = await own.scan(ownPids: Set([p.pid].compactMap { $0 }))
                if case .none = v {} else { CHECK(false, "P4: the app's own server is no orphan (\(v))") }
                let other = await own.scan()
                CHECK(other.orphan?.adoptable == true, "P4: seen from a fresh app, the live server is adoptable (\(other))")
            } else {
                CHECK(false, "P4: server.lock under $HOME/Library/Application Support/NemoEngine (\(own.read()))")
            }
            if let d = s.devLock {
                CHECK(d.held == true, "P4: dev lock held while loaded (respect_dev_lock default on) (\(d))")
            }
        } else {
            CHECK(s.idle?.unloadAt == nil && StatusText.line(phase: .ready, idle: s.idle, autoload: true, now: Date()) == "Ready",
                  "pre-P4: no countdown (timer \(s.idle?.timer ?? "nil"))")
        }
        CHECK(s.memory?.hwMemsize ?? 0 > 0, "status memory.hw_memsize")
        CHECK(s.build?.isEmpty == false, "status build id")
        w.follow(client)
        CHECK(await w.wait("first events frame", timeout: 10, { $0.admin.first?.state == "ready" }), "/admin/events starts with state ready")

        let t = await client.testChat()
        CHECK(t.ok && t.httpStatus == 200, "1-token chat (\(t.message))")
        CHECK(t.message.hasPrefix("1 token"), "exactly one completion token (\(t.message))")
        CHECK(await w.wait("request_end event", timeout: 10, { $0.admin.contains { $0.type == "request_end" } }), "request_end event")
        if let e = w.admin.first(where: { $0.type == "request_end" }), let r = RequestSummary(event: e) {
            CHECK(r.generated == 1 && r.promptTokens > 0, "request_end summary (\(r.generated) generated, \(r.promptTokens) prompt)")
        }
        let models = await client.testModels()
        CHECK(models.ok && models.message.contains("nemochonk-nano"), "/v1/models (\(models.message))")
        let msgs = await client.testMessages()
        if msgs.httpStatus == 404 {
            CHECK(msgs.message.contains("P2"), "/v1/messages without P2: 404 explained (\(msgs.message))")
        } else {
            CHECK(msgs.ok, "/v1/messages with P2: 1-token answer (\(msgs.httpStatus) \(msgs.message))")
        }
        let s2 = try await client.status()
        CHECK(s2.totals?.requests ?? 0 >= 1, "totals.requests counts the chat")

        // reload-tier change by a partial document (keeps the 1 MiB arena of the --arena-mb flag; a full
        // document would carry arena_mb "auto" — sized for real weights — into the next load)
        var r = try await client.putConfig(["model": ["ctx": 4096]])
        CHECK(r.errors.isEmpty && r.needsReload == ["model.ctx"], "PUT model.ctx needs reload (\(r.needsReload))")
        let st3 = try await client.status()
        CHECK(st3.configPending?.needsReload?.contains("model.ctx") == true, "status.config_pending.needs_reload")

        // unload → unloaded(manual) → load (picks up ctx 4096) → ready
        try await client.unload()
        CHECK(await w.wait("unloaded", { if case .unloaded = $0.phase { return true }; return false }), "unload → unloaded")
        if case .unloaded(let why) = w.phase { CHECK(why == "manual", "unloaded reason manual (\(why ?? "nil"))") }
        try await client.load()
        CHECK(await w.wait("ready after load", { $0.phase == .ready }), "load → ready")
        CHECK(w.admin.contains { $0.loadPhase != nil }, "load_phase events during the load")
        let s4 = try await client.status()
        CHECK(s4.model?.ctx == 4096, "reload applied the pending ctx (\(String(describing: s4.model?.ctx)))")
        let t2 = await client.testChat()
        CHECK(t2.ok, "chat after reload (\(t2.message))")

        // the GUI writes "" for the path knobs it leaves at the engine default; a server that reads them (P4)
        // must keep the default for "" — a reload after such a PUT still loads (tekken "" would break the tokenizer)
        r = try await client.putConfig(["model": ["advanced": ["tekken": "", "kernels_dir": "", "arena_warm_file": ""]]])
        CHECK(r.errors.isEmpty, "PUT empty path knobs accepted (\(r.errors))")
        try await client.unload()
        CHECK(await w.wait("unloaded (paths)", { if case .unloaded = $0.phase { return true }; return false }), "unload after the path PUT")
        try await client.load()
        CHECK(await w.wait("ready (paths)", { $0.phase == .ready || $0.isError }) && w.phase == .ready,
              "reload with empty path knobs → ready (\(w.phase))")
        let t3 = await client.testChat()
        CHECK(t3.ok, "chat after the path reload (\(t3.message))")

        // the GUI's full documents (no reload after these): live, reload-tier and invalid
        var live = c
        live.gen.temperature = 0.7
        live.model.ctx = 4096
        r = try await client.putConfig(ConfigDocument(config: live).json)
        CHECK(r.errors.isEmpty && r.applied.contains("gen.temperature"), "PUT full doc: live gen.temperature (\(r.applied))")
        var reload = live
        reload.model.ctx = 8192
        r = try await client.putConfig(ConfigDocument(config: reload).json)
        CHECK(r.needsReload.contains("model.ctx"), "PUT full doc: model.ctx needs reload (\(r.needsReload))")
        CHECK(!r.needsRestart.contains("gen.temperature"), "live keys are not restart keys")
        var knob = reload
        knob.model.advanced.stallFactor += 1   // pre-P4: an argv-flag knob the server does not read
        knob.model.respectDevLock.toggle()     // pre-P4: stored only
        r = try await client.putConfig(ConfigDocument(config: knob).json)
        if caps.p4 {
            // the full document also carries network.port, which differs from the spawn flag --port 0:
            // that is restart tier by design; no model.* key may be
            CHECK(r.engineReloadKeys(caps).contains("model.advanced.stall_factor")
                  && !r.engineRestartKeys(caps).contains { $0.hasPrefix("model.") },
                  "P4: every advanced knob is reload tier (\(r.needsReload); restart \(r.engineRestartKeys(caps)))")
            CHECK(r.engineReloadKeys(caps).contains("model.respect_dev_lock"), "P4: respect_dev_lock is a reload key")
        } else {
            CHECK(r.needsReload.contains("model.advanced.stall_factor") && r.engineRestartKeys(caps).contains("model.advanced.stall_factor")
                  && !r.engineReloadKeys(caps).contains("model.advanced.stall_factor"),
                  "flag-only knob: server says reload, GUI shows restart (\(r.needsReload) → \(r.engineRestartKeys(caps)))")
            CHECK(!r.engineReloadKeys(caps).contains("model.respect_dev_lock") && !r.engineRestartKeys(caps).contains("model.respect_dev_lock"),
                  "stored-only key: no pending tier (\(r.engineReloadKeys(caps)))")
        }
        var bad = knob
        bad.gen.topP = 0
        r = try await client.putConfig(ConfigDocument(config: bad).json)
        CHECK(r.errors.contains { $0.key == "gen.top_p" }, "PUT invalid top_p → errors[] (\(r.errors))")
        let cfg = try await client.config()
        CHECK(cfg["gen"]?["temperature"]?.doubleValue == 0.7, "GET /admin/config reflects the live change")
        CHECK(cfg["app"]?["notifications"] != nil && cfg["model"]?["advanced"]?["stall_factor"] != nil,
              "GUI-only / flag-only keys survive the server round trip")
        let lines = try await client.logs(tail: 20)
        CHECK(!lines.isEmpty, "/admin/logs?tail=20 (\(lines.count) lines)")

        // graceful stop: SIGTERM → exit 0 + summary
        w.apply(.stopRequested)
        let x = await p.terminate(grace: 10)
        w.stopFollowing()
        CHECK(x.kind == .ok, "SIGTERM → exit 0 (\(x))")
        CHECK(x.summary?.status == "ok" && x.summary?.exitCode == 0, "summary parsed (\(String(describing: x.summary)))")
        CHECK(await w.wait("stopped", timeout: 5, { $0.phase == .stopped }), "machine → stopped")
        let ev = w.snapshot
        CHECK(ev.contains(.state("loading")) && ev.contains(.state("ready")), "stdout state lines")
        if case .exited = ev.last {} else { CHECK(false, "exited is the last event") }
        let logText = (try? String(contentsOf: log, encoding: .utf8)) ?? ""
        CHECK(logText.contains("\"listening\""), "engine log file written (--log-file)")
    }

    // ---- 2. lazy start: unloaded(startup) → POST /admin/load → ready → POST /admin/shutdown → exit 0
    func lazyAndAdminShutdown() async throws {
        let (p, w, _) = try spawn("lazy", config(weights: a.model), extra: ["--port", "0", "--arena-mb", "1", "--load-on-start", "lazy",
                                                                               "--autoload", "off"])   // P4: else a request autoloads
        defer { _ = p.signal(SIGKILL) }
        CHECK(await w.wait("unloaded", { $0.phase == .unloaded(reason: "startup") }), "lazy start → unloaded(startup)")
        guard let port = w.listen?.port else { return }
        let client = AdminClient(port: port, adminToken: token)
        let t = await client.testChat()
        CHECK(!t.ok && t.httpStatus == 503, "chat while unloaded → 503 (\(t.httpStatus) \(t.message))")
        try await client.load()
        CHECK(await w.wait("ready", { $0.phase == .ready }), "load → ready")
        try await client.shutdown()
        let x = await p.waitForExit()
        CHECK(x.kind == .ok && x.summary?.status == "ok", "POST /admin/shutdown → exit 0 (\(x))")
        CHECK(await w.wait("stopped", timeout: 5, { $0.phase == .stopped }), "a shutdown from elsewhere is a normal stop")
    }

    // ---- 3. port busy: validation flags it, the server exits 3, the machine offers "Use next free port"
    func portBusy() async throws {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        defer { close(fd) }
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr)
        _ = withUnsafePointer(to: &addr) { $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { Darwin.bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) } }
        Darwin.listen(fd, 1)
        var len = socklen_t(MemoryLayout<sockaddr_in>.size)
        _ = withUnsafeMutablePointer(to: &addr) { $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { getsockname(fd, $0, &len) } }
        let port = Int(UInt16(bigEndian: addr.sin_port))
        var c = config(weights: a.model)
        c.network.port = port
        let pre = Validator.validate(c, context: ValidationContext(portIsFree: { h, p in PortProbe.isFree(host: h, port: p) }))
        CHECK(pre.errors.first?.key == "network.port" && pre.errors.first?.fix == "Use next free port",
              "validation: port \(port) in use (\(pre.errors))")
        CHECK(PortProbe.owner(port: port) != nil, "lsof names the owner")
        let next = PortProbe.nextFree(after: port)
        CHECK(next != nil && next != port, "next free port (\(String(describing: next)))")
        // the server's own answer (exit 3), as when the port is taken between check and bind
        let (p, w, _) = try spawn("portbusy", c, extra: ["--arena-mb", "1"])
        defer { _ = p.signal(SIGKILL) }
        let x = await p.waitForExit()
        CHECK(x.kind == .portInUse && x.summary?.exitCode == 3, "port in use → exit 3 (\(x), \(String(describing: x.summary)))")
        CHECK(await w.wait("error", timeout: 5, { if case .error = $0.phase { return true }; return false }), "machine → error")
        if case .error(let f) = w.phase {
            CHECK(f.kind == .portBusy && f.fix == .useNextFreePort, "fault portBusy / Use next free port (\(f))")
        }
    }

    // ---- 4. missing weights: validation blocks; the server exits 1 with the tokenizer error
    func missingWeights() async throws {
        let nope = URL(fileURLWithPath: a.scratch).appendingPathComponent("no-such-weights").path
        let c = config(weights: nope)
        let pre = Validator.validate(c, context: ValidationContext(portIsFree: nil))
        CHECK(pre.errors.contains { $0.key == "model.weights_dir" && $0.fix == "Choose…" }, "validation: weights folder missing (\(pre.errors))")
        let (p, w, _) = try spawn("noweights", c)
        defer { _ = p.signal(SIGKILL) }
        let x = await p.waitForExit()
        CHECK(x.kind == .error && x.summary?.status == "error", "missing weights → exit 1 (\(x))")
        CHECK(await w.wait("error", timeout: 5, { if case .error = $0.phase { return true }; return false }), "machine → error")
        if case .error(let f) = w.phase {
            CHECK(f.kind == .weightsMissing && f.fix == .chooseWeights, "fault weightsMissing / Choose weights (\(f.kind) \(f.message))")
        }
    }

    // ---- 5. failed load: the server stays up in `error` (cause from status), Retry = /admin/load on the same process
    func loadFailedRetry() async throws {
        let fm = FileManager.default
        let model = URL(fileURLWithPath: a.scratch).appendingPathComponent("loadfail-model")
        try? fm.removeItem(at: model)
        try fm.copyItem(at: URL(fileURLWithPath: a.model), to: model)
        let experts = model.appendingPathComponent("experts.bin")
        let good = try Data(contentsOf: experts)
        try good.prefix(good.count / 2).write(to: experts)   // synthetic, ~1 MB: present but short
        let c = config(weights: model.path)
        let pre = Validator.validate(c, context: ValidationContext(portIsFree: nil))
        CHECK(!pre.hasErrors, "validation only checks presence: the truncated model passes (\(pre.errors))")
        let (p, w, _) = try spawn("loadfail", c)
        defer { _ = p.signal(SIGKILL) }
        await w.wait("load error", timeout: 30, { $0.isError || $0.phase == .ready })
        guard case .error(let f0) = w.phase else { return CHECK(false, "truncated experts.bin → error state (\(w.phase))") }
        CHECK(f0.kind == .loadFailed || f0.kind == .weightsMissing, "fault from the stdout state line (\(f0.kind))")
        CHECK(w.processAlive && p.isRunning, "the server keeps running after a failed load")
        guard let port = w.listen?.port else { return CHECK(false, "listening") }
        let client = AdminClient(port: port, adminToken: token)
        let s = try await client.status()
        CHECK(s.state == "error" && s.reason == "load_failed", "status error/load_failed (\(s.state) \(s.reason ?? "-"))")
        CHECK(s.model?.error?.isEmpty == false, "status.model.error carries the cause (\(s.model?.error ?? "nil"))")
        w.apply(.status(s))
        if case .error(let f1) = w.phase {
            CHECK(f1.message.hasPrefix("load failed: ") && f1.message.count > "load failed: ".count,
                  "the fault message gains the cause (\(f1.message))")
        } else { CHECK(false, "still error after the status poll (\(w.phase))") }
        w.apply(.dismissError)
        CHECK(w.isError, "Dismiss does not hide a live server in error")
        // fix the file, Retry: POST /admin/load on the same process
        try good.write(to: experts)
        w.follow(client)
        try await client.load()
        await w.wait("ready after retry", timeout: 30, { $0.phase == .ready })
        CHECK(w.phase == .ready && p.isRunning && p.pid == w.snapshot.compactMap { if case .spawned(let pid) = $0 { return pid } else { return nil } }.first,
              "retry loads on the same process (\(w.phase))")
        let t = await client.testChat()
        CHECK(t.ok, "1-token chat after the retry (\(t.message))")
        w.stopFollowing()
        w.apply(.stopRequested)
        let x = await p.terminate()
        CHECK(x.kind == .ok, "clean stop (\(x))")
        CHECK(await w.wait("stopped", timeout: 5, { $0.phase == .stopped && !$0.processAlive }), "machine stopped, process gone")
        try? fm.removeItem(at: model)
    }

    // ---- 6. orphan adoption: a running server found through a server.lock (written here as the P4 server
    // writes it, so this runs on any server build), adopted like the app does (AdoptedServer + the lock's admin
    // token), driven through unload / memory-pressure unload / load, stopped as Quit stops it; stale and
    // "Stop it" paths on the real process table.
    func orphanAdopt() async throws {
        let (p, w, _) = try spawn("orphan", config(weights: a.model))
        defer { _ = p.signal(SIGKILL) }
        guard await w.wait("ready", { $0.phase == .ready || $0.isError }), let port = w.listen?.port, let pid = p.pid else { return }
        let dir = URL(fileURLWithPath: a.scratch).appendingPathComponent("orphan")
        let lockURL = dir.appendingPathComponent("server.lock")
        func writeLock(_ info: ServerLockInfo) throws { try info.json.compactData.write(to: lockURL, options: .atomic) }
        let info = ServerLockInfo(pid: pid, host: "127.0.0.1", port: port, startedAt: Date(), version: "smoke", adminToken: token)
        try writeLock(info)
        let lock = ServerLock(url: lockURL)

        // the scan: alive + adoptable; our own child is not an orphan; a wrong token is not adoptable
        let v = await lock.scan()
        guard case .alive(let o) = v else { return CHECK(false, "scan finds the running server (\(v))") }
        CHECK(o.adoptable && o.pid == pid && o.port == port && o.state == "ready", "orphan: adoptable, pid/port from the lock (\(o))")
        CHECK(FileManager.default.fileExists(atPath: lockURL.path), "a live server's lock is kept")
        let own = await lock.scan(ownPids: [pid])
        CHECK(own == .none, "the app's own server is not an orphan (\(own))")
        var wrong = info
        wrong.adminToken = "not-the-token"
        try writeLock(wrong)
        let wv = await lock.scan()
        CHECK(wv.orphan?.adoptable == false && wv.orphan?.note?.contains("401") == true, "wrong admin token: Stop it only (\(wv))")
        try writeLock(info)

        // adopt: the machine sees spawned + listening, then follows /admin/* with the lock's token
        let adopted = AdoptedServer(info: info, lockURL: lockURL)
        let aw = Watch(adopted)
        adopted.start()
        CHECK(await aw.wait("adopted listening", timeout: 5, { $0.listen?.port == port && $0.processAlive }), "adopted: listening from the lock")
        let client = AdminClient(port: info.port, adminToken: info.adminToken!)
        aw.follow(client)
        CHECK(await aw.wait("adopted ready", timeout: 10, { $0.phase == .ready }), "adopted: ready from /admin/events (\(aw.phase))")
        let t = await client.testChat()
        CHECK(t.ok, "chat through the adopted server (\(t.message))")

        // memory pressure (critical) while idle → the policy unloads; never while a request is active
        var st = try await client.status()
        aw.apply(.status(st))
        let busyAction = MemoryPressurePolicy.decide(level: .critical, enabled: true, phase: .busy(BusyInfo()), processAlive: true,
                                                     status: st, lastUnloadRequest: nil, now: Date())
        CHECK(busyAction == .later("a generation is running"), "memory pressure mid-generation: kept, re-checked at ready (\(busyAction))")
        let action = MemoryPressurePolicy.decide(level: .critical, enabled: true, phase: aw.phase, processAlive: aw.processAlive,
                                                 status: st, lastUnloadRequest: nil, now: Date())
        CHECK(action == .unload, "critical pressure on an idle ready model → unload (\(action))")
        if action == .unload { try await client.unload(force: false) }
        CHECK(await aw.wait("unloaded (pressure)", timeout: 10, { if case .unloaded = $0.phase { return true }; return false }),
              "memory-pressure unload → unloaded (\(aw.phase))")
        st = try await client.status()
        CHECK(st.model?.loaded == false, "status: model unloaded")
        CHECK(StatusText.line(phase: aw.phase, idle: st.idle, autoload: true, unloadCause: .memoryPressure, now: Date())
              == "Idle — model unloaded under memory pressure (loads on next request)", "status line names the cause")
        try await client.load()
        CHECK(await aw.wait("adopted reload", timeout: 30, { $0.phase == .ready }), "load on the adopted server → ready")

        // Quit stops an adopted server: SIGTERM → graceful exit 0 → machine stopped
        aw.apply(.stopRequested)
        let x = await adopted.terminate(grace: 10)
        aw.stopFollowing()
        CHECK(x.kind == .ok, "adopted server stopped gracefully (\(x))")
        CHECK(await aw.wait("adopted stopped", timeout: 5, { $0.phase == .stopped && !$0.processAlive }), "machine stopped")
        let px = await p.waitForExit()
        CHECK(px.kind == .ok && px.summary?.status == "ok", "the server's own exit: 0 with summary (\(px))")
        // the P1–P3 server does not remove the lock: now stale (dead pid) → removed by the scan
        let after = await lock.scan()
        if case .stale = after {} else { CHECK(false, "the lock of a gone server is stale (\(after))") }
        CHECK(!FileManager.default.fileExists(atPath: lockURL.path), "stale lock removed")

        // "Stop it" on a second orphan (without adopting)
        let (p2, w2, _) = try spawn("orphan-stop", config(weights: a.model), extra: ["--port", "0", "--arena-mb", "1", "--load-on-start", "lazy"])
        defer { _ = p2.signal(SIGKILL) }
        guard await w2.wait("unloaded", { $0.phase == .unloaded(reason: "startup") }), let port2 = w2.listen?.port, let pid2 = p2.pid else { return }
        try writeLock(ServerLockInfo(pid: pid2, port: port2, adminToken: token))
        let v2 = await lock.scan()
        CHECK(v2.orphan?.state == "unloaded", "second orphan found, unloaded (\(v2))")
        try await AdminClient(port: port2, adminToken: token).shutdown()
        let stopped = await OrphanStopper.stop(pid: pid2, signalFirst: false, grace: 10)
        CHECK(stopped, "Stop it: POST /admin/shutdown, then the pid is gone")
        let x2 = await p2.waitForExit()
        CHECK(x2.kind == .ok, "stopped orphan exited 0 (\(x2))")
        let v3 = await lock.scan()
        if case .stale = v3 {} else { CHECK(false, "its lock is stale afterwards (\(v3))") }
    }

    // ---- 7. the assembled bundle: resolve Helpers/nemo + Resources kernels, serve the metal synthetic model
    func bundle(app: String, metalModel: String) async throws {
        let b = URL(fileURLWithPath: app)
        let info = NSDictionary(contentsOf: b.appendingPathComponent("Contents/Info.plist")) as? [String: Any] ?? [:]
        CHECK(info["CFBundleIdentifier"] as? String == "local.nemo.engine", "Info.plist bundle id")
        CHECK(info["LSUIElement"] as? Bool == true, "Info.plist LSUIElement")
        CHECK(info["LSMinimumSystemVersion"] as? String == "15.0", "Info.plist LSMinimumSystemVersion")
        CHECK((info["CFBundleShortVersionString"] as? String)?.isEmpty == false, "Info.plist version")
        CHECK((info["NemoBuildCommit"] as? String)?.isEmpty == false, "Info.plist NemoBuildCommit")
        guard let eng = EngineLocator.resolve(enginePath: "", bundleURL: b, environment: [:]) else {
            CHECK(false, "bundle engine resolves")
            return
        }
        CHECK(eng.source == .bundle, "engine from Contents/Helpers")
        CHECK(eng.kernelsDir == b.appendingPathComponent("Contents/Resources").path, "kernels dir = Contents/Resources (\(eng.kernelsDir ?? "nil"))")
        let (p, w, _) = try spawn("bundle-metal", config(weights: metalModel, backend: .metal), engine: eng.url, kernelsDir: eng.kernelsDir)
        defer { _ = p.signal(SIGKILL) }
        CHECK(p.arguments.contains("--kernels-dir"), "argv passes --kernels-dir")
        await w.wait("ready (metal, bundle kernels)", { $0.phase == .ready || $0.isError })
        CHECK(w.phase == .ready, "bundled engine + bundled kernels load the metal synthetic model (\(w.phase))")
        if let port = w.listen?.port {
            let client = AdminClient(port: port, adminToken: token)
            let s = try await client.status()
            CHECK(s.model?.backend == "metal", "backend metal")
            let t = await client.testChat()
            CHECK(t.ok, "1-token chat on the bundled engine (\(t.message))")
        }
        w.apply(.stopRequested)
        let x = await p.terminate()
        CHECK(x.kind == .ok, "bundle server stops cleanly (\(x))")
    }
}

@main
struct SmokeMain {
    static func main() async {
        // tests/gui_smoke.sh without a built app: the same §11 diagnostic check as `NemoEngine --update-check-json`
        if UpdateDiagnostic.requested(CommandLine.arguments) {
            let (out, code) = await UpdateDiagnostic.run(arguments: CommandLine.arguments, build: BuildInfo(version: "", commit: ""))
            print(out)
            exit(code)
        }
        let args = Args.parse()
        let s = Smoke(a: args)
        let t0 = Date()
        var cases: [(String, () async throws -> Void)] = [
            ("lifecycle", s.lifecycle), ("lazy+admin-shutdown", s.lazyAndAdminShutdown), ("port-busy", s.portBusy),
            ("missing-weights", s.missingWeights), ("load-failed+retry", s.loadFailedRetry), ("orphan-adopt", s.orphanAdopt),
        ]
        if let app = args.app, let mm = args.metalModel {
            cases.append(("bundle", { try await s.bundle(app: app, metalModel: mm) }))
        }
        for (name, f) in cases {
            let before = C.failed
            let c0 = Date()
            do { try await f() } catch { CHECK(false, "\(name) threw \(error)") }
            print(String(format: "  %@ %@ (%.1f s)", C.failed == before ? "ok  " : "FAIL", name, Date().timeIntervalSince(c0)))
        }
        print(String(format: "nemo-gui-smoke: %d cases, %d checks, %d failed, %.1f s", cases.count, C.n, C.failed, Date().timeIntervalSince(t0)))
        exit(C.failed == 0 ? 0 : 1)
    }
}
