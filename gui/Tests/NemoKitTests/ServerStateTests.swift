import XCTest

@testable import NemoKit

/// The §1 state machine, driven with the inputs the app feeds it.
final class ServerStateTests: XCTestCase {
    func ev(_ type: String, _ data: JSONValue) -> MachineEvent { .adminEvent(AdminEvent(type: type, data: data)) }

    func testHappyPathStartLoadServeStop() throws {
        var m = ServerMachine()
        XCTAssertEqual(m.phase, .stopped)
        m.apply(.startRequested)
        XCTAssertEqual(m.phase, .starting)
        m.apply(.process(.spawned(pid: 10)))
        m.apply(.process(.listening(host: "127.0.0.1", port: 6366, pid: 10)))
        XCTAssertEqual(m.listen, ListenAddress(host: "127.0.0.1", port: 6366))
        XCTAssertEqual(m.phase, .starting)
        m.apply(.process(.state("loading")))
        XCTAssertEqual(m.phase, .loading(phase: nil))
        m.apply(ev("load_phase", ["phase": "bind_weights", "at_ms": 100, "ms": 50]))
        XCTAssertEqual(m.phase, .loading(phase: "bind_weights"))
        XCTAssertEqual(m.phase.statusLine, "Loading: bind weights")
        m.apply(ev("state", ["state": "loading", "reason": nil]))
        XCTAssertEqual(m.phase, .loading(phase: "bind_weights"), "a repeated loading state keeps the phase mark")
        m.apply(.process(.state("ready")))
        XCTAssertEqual(m.phase, .ready)
        XCTAssertTrue(m.phase.isModelLoaded)
        // a request: status poll then progress events
        var st = try AdminStatus.decode(Data(AdminClientTests.serverStatus.utf8))
        st.state = "busy"
        st.request = AdminStatus.Request(id: "req_1", api: "openai.chat", phase: "prefill", promptTokens: 20480, prefillPos: 3200,
                                         cachedTokens: 0, generated: 0, tokS: 0)
        m.apply(.status(st))
        guard case .busy(let b) = m.phase else { return XCTFail("busy") }
        XCTAssertTrue(b.line.hasPrefix("prefill 3") && b.line.hasSuffix("480 tok"), b.line)
        m.apply(ev("request_progress", ["id": "req_1", "phase": "generating", "generated": 412, "tok_s": 74.1]))
        guard case .busy(let b2) = m.phase else { return XCTFail("busy") }
        XCTAssertEqual(b2.generated, 412)
        XCTAssertTrue(b2.line.hasPrefix("generating") && b2.line.hasSuffix("74 tok/s"), b2.line)
        m.apply(ev("state", ["state": "ready", "reason": nil]))
        XCTAssertEqual(m.phase, .ready)
        // stop
        m.apply(.stopRequested)
        XCTAssertEqual(m.phase, .stopping)
        m.apply(.process(.state("stopping")))
        m.apply(.process(.exited(ServerExit(status: 0, uncaughtSignal: false, summary: nil))))
        XCTAssertEqual(m.phase, .stopped)
        XCTAssertFalse(m.stopping)
    }

    func testLazyStartIsUnloadedStartup() {
        var m = ServerMachine()
        m.apply(.startRequested)
        m.apply(.process(.spawned(pid: 9)))
        m.apply(.process(.state("unloaded")))
        XCTAssertEqual(m.phase, .unloaded(reason: "startup"))
        XCTAssertTrue(m.phase.statusLine.hasPrefix("Idle — model unloaded"))
        m.apply(ev("state", ["state": "unloaded", "reason": "manual"]))
        XCTAssertEqual(m.phase, .unloaded(reason: "manual"))
    }

    func testPortBusyExit() {
        var m = ServerMachine()
        m.apply(.startRequested)
        m.apply(.process(.exited(ServerExit(status: 3, uncaughtSignal: false, summary: ServerSummary(
            status: "error", cmd: "serve", exitCode: 3, error: "bind: Address already in use", signal: nil, phase: nil, raw: .null)))))
        guard case .error(let f) = m.phase else { return XCTFail("\(m.phase)") }
        XCTAssertEqual(f.kind, .portBusy)
        XCTAssertEqual(f.fix, .useNextFreePort)
        m.apply(.dismissError)
        XCTAssertEqual(m.phase, .stopped)
    }

    func testMissingWeightsExit() {
        var m = ServerMachine()
        m.apply(.startRequested)
        m.apply(.process(.exited(ServerExit(status: 1, uncaughtSignal: false, summary: ServerSummary(
            status: "error", cmd: "serve", exitCode: 1, error: "tokenizer: cannot open /x/tekken.json", signal: nil, phase: nil, raw: .null)))))
        guard case .error(let f) = m.phase else { return XCTFail() }
        XCTAssertEqual(f.kind, .weightsMissing)
        XCTAssertEqual(f.fix, .chooseWeights)
    }

    func testCrashAndLoadFailure() {
        var m = ServerMachine()
        m.apply(.startRequested)
        m.apply(.process(.state("ready")))
        m.apply(.process(.exited(ServerExit(status: 11, uncaughtSignal: true, summary: nil))))
        guard case .error(let f) = m.phase else { return XCTFail() }
        XCTAssertEqual(f.kind, .crash)
        XCTAssertEqual(f.fix, .restart)
        XCTAssertEqual(m.phase.symbol, "exclamationmark.triangle.fill")

        var l = ServerMachine()
        l.apply(.startRequested)
        l.apply(.process(.spawned(pid: 11)))
        l.apply(.process(.state("loading")))
        l.apply(ev("warn", ["message": "load failed: model: expert 0 of layer 1 incomplete"]))
        l.apply(ev("state", ["state": "error", "reason": "load_failed"]))
        guard case .error(let lf) = l.phase else { return XCTFail() }
        XCTAssertEqual(lf.kind, .loadFailed)
        XCTAssertEqual(lf.fix, .retry)
        XCTAssertTrue(lf.message.contains("incomplete"))
    }

    /// A failed load leaves the server listening in `error` (REPORT-serve): the process is alive, status/events
    /// still flow (the message gains `model.error`), Retry is `/admin/load`, and Stop goes through `stopping`.
    func testLoadFailureKeepsProcessAlive() throws {
        var m = ServerMachine()
        m.apply(.startRequested)
        m.apply(.process(.spawned(pid: 12)))
        XCTAssertTrue(m.processAlive)
        m.apply(.process(.listening(host: "127.0.0.1", port: 6366, pid: 12)))
        m.apply(.process(.state("loading")))
        m.apply(.process(.state("error")))
        guard case .error(let f0) = m.phase else { return XCTFail("error") }
        XCTAssertEqual(f0.kind, .loadFailed)
        XCTAssertEqual(f0.message, "load failed")
        XCTAssertFalse(m.phase.isRunning)
        XCTAssertTrue(m.processAlive, "the server keeps listening after a failed load")
        // the status poll carries the cause
        var st = try AdminStatus.decode(Data(AdminClientTests.serverStatus.utf8))
        st.state = "error"
        st.reason = "load_failed"
        st.model?.error = "metal: cannot compile kernels/dsa/attn.metal"
        m.apply(.status(st))
        guard case .error(let f1) = m.phase else { return XCTFail("error") }
        XCTAssertEqual(f1.message, "load failed: metal: cannot compile kernels/dsa/attn.metal")
        XCTAssertEqual(f1.fix, .retry)
        // dismiss does not hide a live server
        m.apply(.dismissError)
        guard case .error = m.phase else { return XCTFail("dismiss keeps a live server in error") }
        // retry = /admin/load on the same process
        m.apply(ev("state", ["state": "loading", "reason": nil]))
        XCTAssertEqual(m.phase, .loading(phase: nil))
        m.apply(ev("state", ["state": "error", "reason": "load_failed"]))
        // stop from the error state
        m.apply(.stopRequested)
        XCTAssertEqual(m.phase, .stopping)
        m.apply(.status(st))
        XCTAssertEqual(m.phase, .stopping, "status after a stop request does not resurrect the error")
        m.apply(.process(.exited(ServerExit(status: 130, uncaughtSignal: false, summary: nil))))
        XCTAssertEqual(m.phase, .stopped)
        XCTAssertFalse(m.processAlive)
        // after exit, stale status is ignored and dismiss works again
        m.apply(.status(st))
        XCTAssertEqual(m.phase, .stopped)
    }

    func testStopDuringStartAndSignalExit() {
        var m = ServerMachine()
        m.apply(.startRequested)
        m.apply(.stopRequested)
        XCTAssertEqual(m.phase, .stopping)
        m.apply(.process(.state("ready")))
        XCTAssertEqual(m.phase, .stopping, "lifecycle lines after a stop request do not resurrect the state")
        m.apply(.process(.exited(ServerExit(status: 9, uncaughtSignal: true, summary: nil))))
        XCTAssertEqual(m.phase, .stopped, "SIGKILL after the grace period is still a requested stop")
    }

    func testEveryPhaseHasDistinctGlyphAndLabel() {
        let phases: [ServerPhase] = [.stopped, .starting, .unloaded(reason: nil), .loading(phase: nil), .ready, .busy(BusyInfo()),
                                     .error(ServerFault(kind: .crash, message: "x", fix: .restart))]
        XCTAssertEqual(Set(phases.map(\.symbol)).count, phases.count, "the state is never colour alone")
        XCTAssertTrue(phases.allSatisfy { $0.accessibilityLabel.hasPrefix("NemoEngine: ") })
    }
}
