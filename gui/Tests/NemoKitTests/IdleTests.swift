import XCTest

@testable import NemoKit

/// Auto-idle on the GUI side: the countdown from `idle.unload_at` (unix seconds), the status texts, the
/// memory-pressure decision, the dev-lock line, and what a P4 status looks like to the decoder.
final class IdleTests: XCTestCase {
    let now = Date(timeIntervalSince1970: 1_766_100_000)

    // MARK: countdown

    func testCountdownFormatting() {
        XCTAssertEqual(Format.countdown(760), "12:40")
        XCTAssertEqual(Format.countdown(0), "0:00")
        XCTAssertEqual(Format.countdown(59.6), "1:00")
        XCTAssertEqual(Format.countdown(3599), "59:59")
        XCTAssertEqual(Format.countdown(3723), "1:02:03")
        XCTAssertEqual(Format.countdown(720 * 60), "12:00:00")
        XCTAssertEqual(Format.countdown(-5), "0:00")
    }

    func testRemainingOnlyWhileReadyAndFresh() {
        let at = now.addingTimeInterval(760)
        XCTAssertEqual(IdleDisplay.remaining(unloadAt: at, phase: .ready, now: now), 760)
        XCTAssertNil(IdleDisplay.remaining(unloadAt: nil, phase: .ready, now: now), "no timer scheduled")
        XCTAssertNil(IdleDisplay.remaining(unloadAt: at, phase: .busy(BusyInfo()), now: now), "the timer never runs during a request")
        XCTAssertNil(IdleDisplay.remaining(unloadAt: at, phase: .unloaded(reason: "idle"), now: now))
        XCTAssertEqual(IdleDisplay.remaining(unloadAt: now.addingTimeInterval(-3), phase: .ready, now: now), 0, "just due: 0:00")
        XCTAssertNil(IdleDisplay.remaining(unloadAt: now.addingTimeInterval(-6), phase: .ready, now: now), "stale: hidden")
    }

    func testStatusLines() {
        let idle = AdminStatus.Idle(minutes: 15, unloadAt: now.addingTimeInterval(760), timer: "active", autoload: true)
        XCTAssertEqual(StatusText.line(phase: .ready, idle: idle, autoload: true, now: now), "Ready · unloads in 12:40")
        XCTAssertEqual(StatusText.line(phase: .ready, idle: nil, autoload: true, now: now), "Ready")
        XCTAssertEqual(StatusText.line(phase: .unloaded(reason: "idle"), idle: idle, autoload: true, now: now),
                       "Idle — model unloaded after idle (loads on next request)")
        XCTAssertEqual(StatusText.line(phase: .unloaded(reason: "idle"), idle: idle, autoload: false, now: now),
                       "Idle — model unloaded after idle (manual load)")
        XCTAssertEqual(StatusText.line(phase: .unloaded(reason: "manual"), idle: idle, autoload: true, unloadCause: .memoryPressure, now: now),
                       "Idle — model unloaded under memory pressure (loads on next request)")
        // perf2-pressure-guard: the server's own pressure unload reads the same
        XCTAssertEqual(StatusText.line(phase: .unloaded(reason: "pressure"), idle: idle, autoload: true, now: now),
                       "Idle — model unloaded under memory pressure (loads on next request)")
        XCTAssertEqual(StatusText.line(phase: .unloaded(reason: "pressure"), idle: idle, autoload: false, now: now),
                       "Idle — model unloaded under memory pressure (manual load)")
        let busy = ServerPhase.error(ServerFault(kind: .portBusy, message: "Port 6366 is in use", fix: .useNextFreePort))
        XCTAssertEqual(StatusText.line(phase: busy, idle: nil, autoload: true, portOwner: "python3 (pid 9)", now: now),
                       "Port 6366 is in use — held by python3 (pid 9)")
        XCTAssertEqual(ServerPhase.unloaded(reason: "startup").statusLine, "Idle — model unloaded (loads on next request)")
    }

    func testIdleSummaryAndAutoload() {
        func s(_ idle: AdminStatus.Idle?, _ phase: ServerPhase, autoload: Bool = true) -> String? {
            IdleDisplay.summary(idle: idle, phase: phase, configMinutes: 30, autoload: autoload, now: now)
        }
        XCTAssertNil(s(nil, .ready), "no status: no row")
        XCTAssertEqual(s(AdminStatus.Idle(minutes: 15, unloadAt: nil, timer: "not_implemented"), .ready),
                       "not run by this server build (idle.timer \"not_implemented\")")
        let active = AdminStatus.Idle(minutes: 15, unloadAt: now.addingTimeInterval(90), timer: "active")
        XCTAssertEqual(s(active, .ready), "unloads in 1:30 (after 15 min idle) · loads on next request")
        XCTAssertEqual(s(active, .ready, autoload: false), "unloads in 1:30 (after 15 min idle) · manual load")
        XCTAssertEqual(s(AdminStatus.Idle(minutes: nil, unloadAt: nil, timer: "active"), .ready), "after 30 min idle · loads on next request",
                       "minutes from config.json when the status has none")
        XCTAssertEqual(s(active, .busy(BusyInfo())), "paused while a request runs; 15 min after the last one · loads on next request")
        XCTAssertEqual(s(active, .unloaded(reason: "idle"), autoload: false), "model unloaded · manual load")
        XCTAssertEqual(s(AdminStatus.Idle(minutes: 0, unloadAt: nil, timer: "off"), .ready), "off (never unloads when idle) · loads on next request")
        // autoload: the server's value when it reports one, else config.json's
        XCTAssertFalse(IdleDisplay.autoload(status: AdminStatus.Idle(minutes: 15, unloadAt: nil, timer: "active", autoload: false), config: true))
        XCTAssertTrue(IdleDisplay.autoload(status: AdminStatus.Idle(minutes: 15, unloadAt: nil, timer: "active"), config: true))
        XCTAssertFalse(IdleDisplay.autoload(status: nil, config: false))
    }

    // MARK: a P4 status document

    static let p4Status = #"""
    {"state":"ready","reason":null,"pid":4242,"uptime_s":12,"build":"p4a","listen":{"host":"127.0.0.1","port":6366},
     "model":{"loaded":true,"id":"nemochonk-nano","ctx":131072,"backend":"metal","spec":"off","load_ms":5830,"warm":{"ok":true,"restored":7086},"error":null},
     "idle":{"minutes":15,"unload_at":1766100760,"timer":"active","autoload":false},
     "dev_lock":{"held":true,"path":"/Users/x/nemo-engine/.realrun.lockdir"},
     "queue":{"depth":0,"max":4},"request":null,"totals":{"requests":1,"generated_tokens":2,"errors":0},
     "config_pending":{"needs_reload":[],"needs_restart":[]}}
    """#

    func testDecodesAP4Status() throws {
        let s = try AdminStatus.decode(Data(Self.p4Status.utf8))
        XCTAssertEqual(s.idle?.unloadAt, Date(timeIntervalSince1970: 1_766_100_760), "unix seconds, integer")
        XCTAssertEqual(s.idle?.autoload, false)
        XCTAssertTrue(s.idle?.timerImplemented == true)
        XCTAssertEqual(s.devLock, AdminStatus.DevLock(held: true, path: "/Users/x/nemo-engine/.realrun.lockdir"))
        XCTAssertTrue(ServerCapabilities(status: s).p4)
        XCTAssertEqual(StatusText.line(phase: .ready, idle: s.idle, autoload: IdleDisplay.autoload(status: s.idle, config: true), now: now),
                       "Ready · unloads in 12:40")
        // a P1–P3 status
        let old = try AdminStatus.decode(Data(AdminClientTests.serverStatus.utf8))
        XCTAssertFalse(ServerCapabilities(status: old).p4)
        XCTAssertNil(old.devLock)
        XCTAssertNil(old.idle?.autoload)
        XCTAssertFalse(ServerCapabilities(status: nil).p4, "unknown = legacy (restart applies everything)")
        XCTAssertTrue(ServerCapabilities(status: AdminStatus(state: "ready", devLock: .init(held: false, path: nil))).p4)
    }

    /// New or reshaped fields hide their part of the UI; they never fail the whole status poll.
    func testLenientStatusDecoding() throws {
        let weird = Self.p4Status
            .replacingOccurrences(of: #""dev_lock":{"held":true,"path":"/Users/x/nemo-engine/.realrun.lockdir"}"#, with: #""dev_lock":"yes""#)
            .replacingOccurrences(of: #""queue":{"depth":0,"max":4}"#, with: #""queue":[1,2]"#)
        let s = try AdminStatus.decode(Data(weird.utf8))
        XCTAssertEqual(s.state, "ready")
        XCTAssertNil(s.devLock)
        XCTAssertNil(s.queue)
        XCTAssertEqual(s.idle?.minutes, 15)
        let idleOdd = try AdminStatus.decode(Data(#"{"state":"ready","idle":{"minutes":"x","unload_at":"soon","timer":3,"autoload":"y"}}"#.utf8))
        XCTAssertNotNil(idleOdd.idle)
        XCTAssertNil(idleOdd.idle?.unloadAt)
        XCTAssertNil(idleOdd.idle?.minutes)
        XCTAssertNil(idleOdd.idle?.autoload)
        XCTAssertFalse(idleOdd.idle?.timerImplemented ?? true)
        XCTAssertThrowsError(try AdminStatus.decode(Data(#"{"idle":{}}"#.utf8)), "state stays required")
    }

    // MARK: memory pressure

    func testMemoryPressureDecision() {
        let ready = AdminStatus(state: "ready", queue: .init(depth: 0, max: 4))
        func d(_ level: MemoryPressureLevel = .critical, enabled: Bool = true, phase: ServerPhase = .ready, alive: Bool = true,
               status: AdminStatus? = nil, last: Date? = nil) -> MemoryPressureAction {
            MemoryPressurePolicy.decide(level: level, enabled: enabled, phase: phase, processAlive: alive, status: status ?? ready,
                                        lastUnloadRequest: last, now: now)
        }
        XCTAssertEqual(d(), .unload)
        XCTAssertEqual(d(enabled: false), .ignore("idle.on_memory_pressure is off"))
        XCTAssertEqual(d(.warning), .ignore("pressure warning is below critical"))
        XCTAssertEqual(d(.normal), .ignore("pressure normal is below critical"))
        XCTAssertEqual(MemoryPressurePolicy.decide(level: .warning, threshold: .warning, enabled: true, phase: .ready, processAlive: true,
                                                   status: ready, lastUnloadRequest: nil, now: now), .unload, "threshold is a parameter")
        XCTAssertEqual(d(alive: false), .ignore("no server"))
        XCTAssertEqual(d(phase: .busy(BusyInfo(phase: "generating", generated: 12))), .later("a generation is running"),
                       "never mid-generation")
        guard case .ignore = d(phase: .unloaded(reason: "idle")) else { return XCTFail("already unloaded") }
        guard case .ignore = d(phase: .loading(phase: "bind_weights")) else { return XCTFail("loading") }
        guard case .ignore = d(phase: .starting) else { return XCTFail("starting") }
        // the poll may lag the phase: an active request or a queue in the status also blocks it
        let active = AdminStatus(state: "busy", request: AdminStatus.Request(id: "req_1", api: "openai.chat", phase: "prefill"))
        XCTAssertEqual(d(status: active), .later("a request is active"))
        XCTAssertEqual(d(status: AdminStatus(state: "ready", queue: .init(depth: 2, max: 4))), .later("2 request(s) queued"))
        XCTAssertEqual(d(last: now.addingTimeInterval(-10)), .ignore("an unload was requested 10 s ago"))
        XCTAssertEqual(d(last: now.addingTimeInterval(-61)), .unload)
        // dispatch event masks → level
        XCTAssertEqual(MemoryPressureLevel(.critical), .critical)
        XCTAssertEqual(MemoryPressureLevel([.warning, .critical]), .critical)
        XCTAssertEqual(MemoryPressureLevel(.warning), .warning)
        XCTAssertEqual(MemoryPressureLevel(.normal), .normal)
    }

    // MARK: dev lock

    func testDevLockLines() throws {
        XCTAssertNil(DevLockDisplay.describe(nil, respect: true, diskOwner: "x"), "absent in status: nothing shown")
        let path = "/tmp/nemo-engine/.realrun.lockdir"
        XCTAssertEqual(DevLockDisplay.describe(.init(held: true, path: path), respect: true, diskOwner: nil),
                       "held by this server while the model is loaded (\(path))")
        XCTAssertEqual(DevLockDisplay.describe(.init(held: false, path: path), respect: true, diskOwner: "12:00:01 pid=77 tools/round7_bench.sh"),
                       "held by another process (dev bench): 12:00:01 pid=77 tools/round7_bench.sh (\(path))")
        XCTAssertEqual(DevLockDisplay.describe(.init(held: false, path: nil, owner: "bench pid=5"), respect: true, diskOwner: nil),
                       "held by another process (dev bench): bench pid=5")
        XCTAssertEqual(DevLockDisplay.describe(.init(held: false, path: nil), respect: true, diskOwner: nil), "free; taken while a model is loaded")
        XCTAssertEqual(DevLockDisplay.describe(.init(held: false, path: nil), respect: false, diskOwner: nil),
                       "not used (Respect the dev lock is off)")
        // the lockdir convention of tools/realrun_lock.sh: <dir>/owner = "HH:MM:SS pid=N cmd"
        let dir = try tempDir().appendingPathComponent(".realrun.lockdir")
        XCTAssertNil(DevLockDisplay.diskOwner(path: dir.path))
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        XCTAssertEqual(DevLockDisplay.diskOwner(path: dir.path), "unknown holder")
        try Data("09:15:00 pid=4321 tools/warm_bench.sh\n".utf8).write(to: dir.appendingPathComponent("owner"))
        XCTAssertEqual(DevLockDisplay.diskOwner(path: dir.path), "09:15:00 pid=4321 tools/warm_bench.sh")
        XCTAssertTrue(DevLockDisplay.defaultPath.hasSuffix("/nemo-engine/.realrun.lockdir"))
    }
}
