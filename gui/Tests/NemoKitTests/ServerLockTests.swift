import Darwin
import XCTest

@testable import NemoKit

/// Orphan adoption (server.lock): the lock document, the pure verdict, the on-disk scan against fixture lock
/// files + a stub HTTP server, the adopted-server handle and "Stop it". No `nemo serve` is involved here (the
/// headless smoke adopts a real one); processes are `/bin/sh` stand-ins that a fake inspector calls "nemo".
final class ServerLockTests: XCTestCase {
    static let lockJSON = #"{"pid":4242,"host":"127.0.0.1","port":6366,"started_at":1766100000,"version":"0.1.0 (abc1234)","admin_token":"tok"}"#

    // MARK: the document

    func testParsesTheContractDocument() throws {
        let i = try ServerLockInfo.parse(Data(Self.lockJSON.utf8))
        XCTAssertEqual(i.pid, 4242)
        XCTAssertEqual(i.host, "127.0.0.1")
        XCTAssertEqual(i.port, 6366)
        XCTAssertEqual(i.startedAt, Date(timeIntervalSince1970: 1_766_100_000))
        XCTAssertEqual(i.version, "0.1.0 (abc1234)")
        XCTAssertEqual(i.adminToken, "tok")
        XCTAssertEqual(try ServerLockInfo.parse(i.json.compactData), i, "json round trip")
        // minimal + lenient
        let m = try ServerLockInfo.parse(Data(#"{"pid":7,"port":7000,"admin_token":"","started_at":1766100000123,"extra":[1]}"#.utf8))
        XCTAssertEqual(m.host, "127.0.0.1")
        XCTAssertNil(m.adminToken, "an empty token counts as absent")
        XCTAssertEqual(m.startedAt?.timeIntervalSince1970 ?? 0, 1_766_100_000.123, accuracy: 0.001)
        XCTAssertNil(m.version)
        for bad in [#"{"port":6366}"#, #"{"pid":0,"port":6366}"#, #"{"pid":1,"port":70000}"#, #"{"pid":"1","port":6366}"#,
                    "[1]", "not json", ""] {
            XCTAssertThrowsError(try ServerLockInfo.parse(Data(bad.utf8)), bad)
        }
    }

    func testLooksLikeEngine() {
        XCTAssertEqual(ProcessFacts(alive: true, executablePath: "/Applications/NemoEngine.app/Contents/Helpers/nemo").looksLikeEngine, true)
        XCTAssertEqual(ProcessFacts(alive: true, executablePath: "/Users/x/nemo-engine/build/nemo").looksLikeEngine, true)
        XCTAssertEqual(ProcessFacts(alive: true, executablePath: "/opt/nemo-dev").looksLikeEngine, true)
        XCTAssertEqual(ProcessFacts(alive: true, executablePath: "/usr/bin/python3").looksLikeEngine, false)
        XCTAssertEqual(ProcessFacts(alive: true, executablePath: "/x/nemonic").looksLikeEngine, false)
        XCTAssertNil(ProcessFacts(alive: true).looksLikeEngine)
        // the real inspector on this test process: alive, a path, not the engine
        let me = SystemProcessInspector().facts(pid: getpid())
        XCTAssertTrue(me.alive)
        XCTAssertNotNil(me.executablePath)
        XCTAssertFalse(SystemProcessInspector().facts(pid: 0).alive)
    }

    // MARK: the verdict (pure)

    func testDecisionMatrix() throws {
        let info = try ServerLockInfo.parse(Data(Self.lockJSON.utf8))
        let nemo = ProcessFacts(alive: true, executablePath: "/b/nemo")
        func probe(_ held: Bool? = true, _ proc: ProcessFacts = nemo, _ health: HealthFact = .ok(state: "ready"),
                   _ status: StatusFact = .pid(4242), info i: ServerLockInfo? = info) -> OrphanProbe {
            OrphanProbe(info: i, parseError: i == nil ? "not JSON" : nil, lockHeld: held, process: proc, health: health, status: status)
        }
        func d(_ p: OrphanProbe, own: Set<Int32> = []) -> OrphanVerdict { OrphanDecision.decide(p, ownPids: own) }

        // healthy, token accepted, same pid → adoptable
        XCTAssertEqual(d(probe()), .alive(OrphanServer(info: info, state: "ready", adoptable: true)))
        // also when flock was not testable or reported free: positive liveness evidence wins
        XCTAssertEqual(d(probe(false)).orphan?.adoptable, true)
        XCTAssertEqual(d(probe(nil, ProcessFacts(alive: true))).orphan?.adoptable, true, "unknown path is not a recycled pid")
        // our own child / already adopted
        XCTAssertEqual(d(probe(), own: [4242]), .none)
        // dead pid → stale (whatever else)
        guard case .stale(let si, let why) = d(probe(true, ProcessFacts(alive: false))) else { return XCTFail("dead pid") }
        XCTAssertEqual(si, info)
        XCTAssertTrue(why.contains("not running"), why)
        // recycled pid (alive, not the engine) → stale; but still held → indeterminate
        guard case .stale(_, let r) = d(probe(false, ProcessFacts(alive: true, executablePath: "/usr/bin/vim"))) else { return XCTFail("recycled") }
        XCTAssertTrue(r.contains("vim"), r)
        guard case .indeterminate = d(probe(true, ProcessFacts(alive: true, executablePath: "/usr/bin/vim"))) else { return XCTFail("held") }
        // /health down: stale unless a process holds the flock
        guard case .stale = d(probe(false, nemo, .unreachable("refused"), .unavailable("-"))) else { return XCTFail("health down, free") }
        guard case .stale = d(probe(nil, nemo, .unreachable("refused"), .unavailable("-"))) else { return XCTFail("health down, untested") }
        guard case .unresponsive(let ui, let uw) = d(probe(true, nemo, .unreachable("timed out"), .unavailable("-"))) else {
            return XCTFail("health down, held")
        }
        XCTAssertEqual(ui, info)
        XCTAssertTrue(uw.contains("timed out"), uw)
        // healthy but not adoptable
        XCTAssertEqual(d(probe(true, nemo, .ok(state: "unloaded"), .rejected(401))),
                       .alive(OrphanServer(info: info, state: "unloaded", adoptable: false, note: "the server refused the lock's admin token (HTTP 401)")))
        let mismatch = d(probe(true, nemo, .ok(state: "ready"), .pid(999))).orphan
        XCTAssertEqual(mismatch?.adoptable, false)
        XCTAssertTrue(mismatch?.note?.contains("999") == true)
        XCTAssertEqual(d(probe(true, nemo, .ok(state: "ready"), .unavailable("the lock carries no admin token"))).orphan?.note,
                       "the lock carries no admin token")
        // unreadable file: stale when nobody holds it, indeterminate when someone does
        guard case .stale(nil, _) = d(probe(false, info: nil)) else { return XCTFail("unreadable free") }
        guard case .indeterminate = d(probe(true, info: nil)) else { return XCTFail("unreadable held") }
    }

    // MARK: the file on disk

    func lockFile(_ text: String?) throws -> ServerLock {
        let dir = try tempDir()
        let u = dir.appendingPathComponent("server.lock")
        if let t = text { try Data(t.utf8).write(to: u) }
        return ServerLock(url: u, inspector: FakeInspector(), session: nil, healthTimeout: 2)
    }

    func testReadAndFlock() throws {
        let absent = try lockFile(nil)
        XCTAssertEqual(absent.read(), .absent)
        XCTAssertNil(absent.isHeld())
        let l = try lockFile(Self.lockJSON)
        guard case .parsed(let i, _) = l.read() else { return XCTFail("parsed") }
        XCTAssertEqual(i.port, 6366)
        XCTAssertEqual(l.isHeld(), false)
        // a holder (another open file description, as the server's) makes it held
        let fd = open(l.url.path, O_RDONLY)
        XCTAssertEqual(flockSyscall(fd, LOCK_EX | LOCK_NB), 0)
        XCTAssertEqual(l.isHeld(), true)
        _ = flockSyscall(fd, LOCK_UN)
        close(fd)
        XCTAssertEqual(l.isHeld(), false)
        guard case .unreadable = try lockFile("{oops").read() else { return XCTFail("unreadable") }
    }

    func testScanRemovesAStaleLock() async throws {
        // a pid that certainly is not running: a child that already exited
        let dead = try exitedPid()
        let l = try lockFile(#"{"pid":\#(dead),"port":6399,"admin_token":"t"}"#)
        let real = ServerLock(url: l.url)   // the real process table
        guard case .stale(let i, _) = await real.scan() else { return XCTFail("stale") }
        XCTAssertEqual(i?.pid, dead)
        XCTAssertFalse(FileManager.default.fileExists(atPath: l.url.path), "stale lock removed")
        let again = await real.scan()
        XCTAssertEqual(again, .none)
        // an unreadable file nobody holds is removed too
        let g = try lockFile("garbage")
        guard case .stale(nil, _) = await g.scan() else { return XCTFail("garbage") }
        XCTAssertFalse(FileManager.default.fileExists(atPath: g.url.path))
    }

    func testRemoveStaleKeepsAChangedOrHeldFile() throws {
        let l = try lockFile(Self.lockJSON)
        let info = try ServerLockInfo.parse(Data(Self.lockJSON.utf8))
        var other = info
        other.pid = 5555
        XCTAssertFalse(l.removeStale(expected: other), "the file now names another server")
        let fd = open(l.url.path, O_RDONLY)
        XCTAssertEqual(flockSyscall(fd, LOCK_EX | LOCK_NB), 0)
        XCTAssertFalse(l.removeStale(expected: info), "held")
        _ = flockSyscall(fd, LOCK_UN)
        close(fd)
        XCTAssertTrue(l.removeStale(expected: info))
        XCTAssertFalse(FileManager.default.fileExists(atPath: l.url.path))
    }

    /// A live "nemo" (fake inspector) behind a stub HTTP server: adoptable when the token is accepted and the
    /// status pid matches; not adoptable when the token is refused; /health down → stale (free) / unresponsive (held).
    func testScanAgainstAStubServer() async throws {
        let pid: Int32 = 424_242
        let server = try StubHTTPServer { r in
            switch r.path {
            case "/health": return (200, #"{"status":"ok","state":"ready"}"#)
            case "/admin/status":
                guard r.headers["x-nemo-admin"] == "good" else { return (401, #"{"error":{"message":"invalid admin token"}}"#) }
                return (200, #"{"state":"ready","pid":\#(pid),"idle":{"minutes":15,"unload_at":null,"timer":"active"}}"#)
            default: return (404, "{}")
            }
        }
        defer { server.stop() }
        let insp = FakeInspector(virtual: [pid: "/Applications/NemoEngine.app/Contents/Helpers/nemo"])
        func lock(token: String?) throws -> ServerLock {
            let dir = try tempDir()
            let u = dir.appendingPathComponent("server.lock")
            try ServerLockInfo(pid: pid, port: server.port, startedAt: Date(), version: "0.1.0", adminToken: token).json.compactData.write(to: u)
            return ServerLock(url: u, inspector: insp)
        }
        let good = try lock(token: "good")
        let v = await good.scan()
        let o = try XCTUnwrap(v.orphan, "\(v)")
        XCTAssertTrue(o.adoptable)
        XCTAssertEqual(o.state, "ready")
        XCTAssertEqual(o.port, server.port)
        XCTAssertTrue(FileManager.default.fileExists(atPath: good.url.path), "a live server's lock is kept")
        XCTAssertEqual(server.requests.map(\.path), ["/health", "/admin/status"])
        XCTAssertEqual(server.requests.last?.headers["x-nemo-admin"], "good")
        let found = await good.findOrphan()
        XCTAssertEqual(found?.pid, pid)
        let own = await good.findOrphan(ownPids: [pid])
        XCTAssertNil(own, "our own server is not an orphan")

        let bad = try lock(token: "stale-token")
        let b = await bad.scan().orphan
        XCTAssertEqual(b?.adoptable, false)
        XCTAssertTrue(b?.note?.contains("401") == true, "\(String(describing: b))")
        let none = try lock(token: nil)
        let noToken = await none.scan().orphan
        XCTAssertEqual(noToken?.note, "the lock carries no admin token")

        // /health down
        server.stop()
        let freeLock = try lock(token: "good")
        guard case .stale = await freeLock.scan() else { return XCTFail("health down + free → stale") }
        XCTAssertFalse(FileManager.default.fileExists(atPath: freeLock.url.path))
        let heldLock = try lock(token: "good")
        let fd = open(heldLock.url.path, O_RDONLY)
        defer { close(fd) }
        XCTAssertEqual(flockSyscall(fd, LOCK_EX | LOCK_NB), 0)
        guard case .unresponsive(let ui, _) = await heldLock.scan() else { return XCTFail("health down + held → unresponsive") }
        XCTAssertEqual(ui.pid, pid)
        XCTAssertTrue(FileManager.default.fileExists(atPath: heldLock.url.path), "a held lock is never removed")
    }

    // MARK: the adopted server handle

    func testAdoptedServerEventsAndGracefulStop() async throws {
        let child = try spawn("exec sleep 30")
        let insp = FakeInspector(enginePids: [child.processIdentifier])
        let lockURL = try tempDir().appendingPathComponent("server.lock")
        let info = ServerLockInfo(pid: child.processIdentifier, port: 6399, adminToken: "t")
        try info.json.compactData.write(to: lockURL)
        let a = AdoptedServer(info: info, lockURL: lockURL, inspector: insp, pollInterval: 0.05)
        XCTAssertFalse(a.isRunning)
        a.start()
        XCTAssertTrue(a.isRunning && a.isAdopted)
        XCTAssertEqual(a.pid, child.processIdentifier)
        let x = await a.terminate(grace: 10)
        XCTAssertEqual(x.kind, .ok, "a stop the app asked for is a clean exit (\(x))")
        var ev: [ServerEvent] = []
        for await e in a.events { ev.append(e) }
        XCTAssertEqual(ev, [.spawned(pid: info.pid), .listening(host: "127.0.0.1", port: 6399, pid: info.pid), .exited(x)])
        XCTAssertFalse(a.signal(SIGTERM), "no signal after the exit")
        // the state machine treats it like a child
        var m = ServerMachine()
        m.apply(.startRequested)
        for e in ev.dropLast() { m.apply(.process(e)) }
        XCTAssertTrue(m.processAlive)
        XCTAssertEqual(m.listen, ListenAddress(host: "127.0.0.1", port: 6399))
        m.apply(.stopRequested)
        m.apply(.process(ev.last!))
        XCTAssertEqual(m.phase, .stopped)
    }

    func testAdoptedServerUnexpectedExit() async throws {
        // lock left behind → error (exit status unknown)
        let c1 = try spawn("exec sleep 30")
        let lock1 = try tempDir().appendingPathComponent("server.lock")
        let i1 = ServerLockInfo(pid: c1.processIdentifier, port: 6399)
        try i1.json.compactData.write(to: lock1)
        let a1 = AdoptedServer(info: i1, lockURL: lock1, inspector: FakeInspector(enginePids: [c1.processIdentifier]), pollInterval: 0.05)
        a1.start()
        kill(c1.processIdentifier, SIGKILL)
        let x1 = await a1.waitForExit()
        XCTAssertEqual(x1.kind, .error)
        XCTAssertTrue(x1.reason.contains("exited unexpectedly"), x1.reason)
        var m = ServerMachine()
        m.apply(.startRequested)
        m.apply(.process(.spawned(pid: i1.pid)))
        m.apply(.process(.exited(x1)))
        guard case .error(let f) = m.phase else { return XCTFail("error") }
        XCTAssertEqual(f.kind, .exited)
        // lock removed by the server on its way out (e.g. POST /admin/shutdown from elsewhere) → clean
        let c2 = try spawn("exec sleep 30")
        let lock2 = try tempDir().appendingPathComponent("server.lock")
        let i2 = ServerLockInfo(pid: c2.processIdentifier, port: 6398)
        try i2.json.compactData.write(to: lock2)
        let a2 = AdoptedServer(info: i2, lockURL: lock2, inspector: FakeInspector(enginePids: [c2.processIdentifier]), pollInterval: 0.05)
        a2.start()
        try FileManager.default.removeItem(at: lock2)
        kill(c2.processIdentifier, SIGTERM)
        let x2 = await a2.waitForExit()
        XCTAssertEqual(x2.kind, .ok, "\(x2)")
    }

    func testAdoptedServerEscalatesAndNeverSignalsAForeignPid() async throws {
        let c = try spawn("trap '' TERM; while :; do sleep 0.05; done")
        try await Task.sleep(nanoseconds: 200_000_000)
        let info = ServerLockInfo(pid: c.processIdentifier, port: 6397)
        let a = AdoptedServer(info: info, lockURL: try tempDir().appendingPathComponent("server.lock"),
                              inspector: FakeInspector(enginePids: [c.processIdentifier]), pollInterval: 0.05)
        a.start()
        let t0 = Date()
        let x = await a.terminate(grace: 0.5)
        XCTAssertGreaterThanOrEqual(Date().timeIntervalSince(t0), 0.45)
        XCTAssertEqual(x, ServerExit(status: SIGKILL, uncaughtSignal: true, summary: nil))
        // a pid that is alive but not the engine (recycled) is never signalled
        let other = try spawn("exec sleep 30")
        defer { kill(other.processIdentifier, SIGKILL) }
        let b = AdoptedServer(info: ServerLockInfo(pid: other.processIdentifier, port: 6396),
                              inspector: FakeInspector(paths: [other.processIdentifier: "/usr/bin/sleep"]), pollInterval: 0.05)
        XCTAssertFalse(b.signal(SIGTERM))
        XCTAssertEqual(kill(other.processIdentifier, 0), 0, "still running")
    }

    func testOrphanStopper() async throws {
        let c = try spawn("exec sleep 30")
        let pid = c.processIdentifier
        let refused = await OrphanStopper.stop(pid: pid, inspector: FakeInspector(paths: [pid: "/bin/sleep"]), grace: 1)
        XCTAssertFalse(refused, "not the engine: refused")
        XCTAssertEqual(kill(pid, 0), 0)
        let gone = await OrphanStopper.stop(pid: pid, inspector: FakeInspector(enginePids: [pid]), grace: 5)
        XCTAssertTrue(gone)
        let already = await OrphanStopper.stop(pid: pid, inspector: FakeInspector(enginePids: [pid]), grace: 1)
        XCTAssertTrue(already, "already gone")
        // signalFirst false (after POST /admin/shutdown): waits, then SIGKILL after the grace period
        let stubborn = try spawn("exec sleep 30")
        let t0 = Date()
        let killed = await OrphanStopper.stop(pid: stubborn.processIdentifier, inspector: FakeInspector(enginePids: [stubborn.processIdentifier]),
                                              signalFirst: false, grace: 0.3)
        XCTAssertTrue(killed)
        XCTAssertGreaterThanOrEqual(Date().timeIntervalSince(t0), 0.25)
    }

    // MARK: helpers

    /// A `/bin/sh -c` child (Foundation reaps it when it exits, so `kill(pid, 0)` turns false).
    func spawn(_ script: String) throws -> Process {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/bin/sh")
        p.arguments = ["-c", script]
        p.standardOutput = FileHandle.nullDevice
        p.standardError = FileHandle.nullDevice
        try p.run()
        addTeardownBlock { if p.isRunning { kill(p.processIdentifier, SIGKILL) } }
        return p
    }

    func exitedPid() throws -> Int32 {
        let p = try spawn("exit 0")
        p.waitUntilExit()
        // reaped: the pid is free (and will not be reused within this test)
        return p.processIdentifier
    }
}

/// Process facts for the tests. `virtual`: pids that exist only here (alive by definition, e.g. the stub
/// server's "nemo"); `paths`: real child pids reported with this executable path while they live;
/// `enginePids`: real child pids that report a `nemo` path while they live. Anything else is not running.
struct FakeInspector: ProcessInspector {
    var virtual: [Int32: String] = [:]
    var paths: [Int32: String] = [:]
    var enginePids: Set<Int32> = []

    func facts(pid: Int32) -> ProcessFacts {
        if let p = virtual[pid] { return ProcessFacts(alive: true, executablePath: p) }
        let live = Darwin.kill(pid, 0) == 0
        if enginePids.contains(pid) { return ProcessFacts(alive: live, executablePath: live ? "/fake/build/nemo" : nil) }
        if let p = paths[pid] { return ProcessFacts(alive: live, executablePath: live ? p : nil) }
        return ProcessFacts(alive: false)
    }
}

/// flock(2) for the tests (the name `flock` is the C struct in Swift).
@_silgen_name("flock") func flockSyscall(_ fd: Int32, _ operation: Int32) -> Int32
