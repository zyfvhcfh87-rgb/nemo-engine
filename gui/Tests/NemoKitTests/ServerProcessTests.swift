import XCTest

@testable import NemoKit

final class ServerProcessTests: XCTestCase {
    // MARK: lifecycle lines (the exact stdout of nemo serve: serve.cpp / core.cpp / engine_host.cpp)

    func testLifecycleLines() {
        XCTAssertEqual(LifecycleLine.parse(#"{"ev":"listening","host":"127.0.0.1","port":6366,"pid":4242}"#),
                       .listening(host: "127.0.0.1", port: 6366, pid: 4242))
        XCTAssertEqual(LifecycleLine.parse(#"{"ev":"state","state":"loading"}"#), .state("loading"))
        XCTAssertEqual(LifecycleLine.parse("hello"), .other("hello"))
        XCTAssertEqual(LifecycleLine.parse(#"{"ev":"other"}"#), .other(#"{"ev":"other"}"#))
        guard case .summary(let s) = LifecycleLine.parse(
            #"{"status":"error","cmd":"serve","exit_code":3,"error":"bind 127.0.0.1:6366: Address already in use","backend":"metal"}"#)
        else { return XCTFail("summary") }
        XCTAssertEqual(s.status, "error")
        XCTAssertEqual(s.exitCode, 3)
        XCTAssertEqual(s.error, "bind 127.0.0.1:6366: Address already in use")
        guard case .summary(let c) = LifecycleLine.parse(#"{"status":"crash","cmd":"serve","signal":11,"phase":"serve","exit_code":139}"#)
        else { return XCTFail("crash summary") }
        XCTAssertEqual(c.signal, 11)
        XCTAssertEqual(c.phase, "serve")
    }

    func testLineSplitter() {
        var s = LineSplitter()
        XCTAssertEqual(s.feed(Data("ab".utf8)), [])
        XCTAssertEqual(s.feed(Data("c\r\nde\n\nf".utf8)), ["abc", "de", ""])
        XCTAssertEqual(s.feed(Data([0xE2, 0x82])), [])
        XCTAssertEqual(s.feed(Data([0xAC, 0x0A])), ["f€"], "a UTF-8 character split across reads is kept whole")
        XCTAssertEqual(s.feed(Data("tail".utf8)), [])
        XCTAssertEqual(s.finish(), ["tail"])
        XCTAssertEqual(s.finish(), [])
    }

    func testExitKinds() {
        func k(_ s: Int32, _ sig: Bool = false) -> ExitKind { ServerExit(status: s, uncaughtSignal: sig, summary: nil).kind }
        XCTAssertEqual(k(0), .ok)
        XCTAssertEqual(k(1), .error)
        XCTAssertEqual(k(2), .usage)
        XCTAssertEqual(k(3), .portInUse)
        XCTAssertEqual(k(130), .interrupted)
        XCTAssertEqual(k(139), .crash(signal: 11))
        XCTAssertEqual(k(9, true), .crash(signal: 9))
        let x = ServerExit(status: 139, uncaughtSignal: false, summary: ServerSummary(
            status: "crash", cmd: "serve", exitCode: 139, error: nil, signal: 11, phase: "decode", raw: .null))
        XCTAssertTrue(x.reason.contains("signal 11") && x.reason.contains("decode"), x.reason)
    }

    // MARK: the process wrapper, on a stand-in child (sh prints what nemo serve prints)

    func run(_ script: String) -> ServerProcess {
        ServerProcess(executable: URL(fileURLWithPath: "/bin/sh"), arguments: ["-c", script], environment: ["PATH": "/usr/bin:/bin"])
    }

    func collect(_ p: ServerProcess) async -> [ServerEvent] {
        var out: [ServerEvent] = []
        for await e in p.events { out.append(e) }
        return out
    }

    func testEventsInOrderAndSummaryBeforeExit() async throws {
        let p = run(#"""
        echo '{"ev":"listening","host":"127.0.0.1","port":6399,"pid":1}'
        echo 'nemo serve: bind failed' >&2
        echo '{"ev":"state","state":"loading"}'
        echo '{"ev":"state","state":"ready"}'
        printf '{"status":"error","cmd":"serve","exit_code":3,"error":"port in use"}'
        exit 3
        """#)
        try p.start()
        let ev = await collect(p)
        guard case .spawned = ev.first else { return XCTFail("\(ev)") }
        let lifecycle = ev.filter { if case .stderr = $0 { return false }; if case .spawned = $0 { return false }; return true }
        XCTAssertEqual(lifecycle.count, 5, "\(lifecycle)")
        XCTAssertEqual(lifecycle[0], .listening(host: "127.0.0.1", port: 6399, pid: 1))
        XCTAssertEqual(lifecycle[1], .state("loading"))
        XCTAssertEqual(lifecycle[2], .state("ready"))
        guard case .stdout(let last) = lifecycle[3], last.contains("exit_code") else { return XCTFail("summary line (no trailing newline)") }
        guard case .exited(let x) = lifecycle[4] else { return XCTFail("exit last") }
        XCTAssertEqual(x.kind, .portInUse)
        XCTAssertEqual(x.summary?.error, "port in use")
        XCTAssertTrue(ev.contains(.stderr("nemo serve: bind failed")))
        XCTAssertFalse(p.isRunning)
        let again = await p.waitForExit()
        XCTAssertEqual(again, x)
    }

    func testTerminateSendsSIGTERM() async throws {
        let p = run("exec sleep 30")
        try p.start()
        try await Task.sleep(nanoseconds: 100_000_000)
        XCTAssertTrue(p.isRunning)
        let t0 = Date()
        let x = await p.terminate(grace: 10)
        XCTAssertLessThan(Date().timeIntervalSince(t0), 5)
        XCTAssertTrue(x.uncaughtSignal)
        XCTAssertEqual(x.status, SIGTERM)
        XCTAssertFalse(p.signal(SIGTERM), "no signal after exit")
    }

    func testTerminateEscalatesToSIGKILL() async throws {
        let p = run("trap '' TERM; exec sleep 30")
        try p.start()
        try await Task.sleep(nanoseconds: 200_000_000)
        let t0 = Date()
        let x = await p.terminate(grace: 0.5)
        let dt = Date().timeIntervalSince(t0)
        XCTAssertGreaterThanOrEqual(dt, 0.45)
        XCTAssertLessThan(dt, 5)
        XCTAssertEqual(x.status, SIGKILL)
        XCTAssertEqual(x.kind, .crash(signal: SIGKILL))
    }

    func testSpawnFailure() {
        let p = ServerProcess(executable: URL(fileURLWithPath: "/nonexistent/nemo"), arguments: ["serve"], environment: [:])
        XCTAssertThrowsError(try p.start())
        XCTAssertFalse(p.isRunning)
    }

    // MARK: engine resolution

    func testEngineLocatorOrder() {
        let bundle = URL(fileURLWithPath: "/Apps/NemoEngine.app")
        let helper = "/Apps/NemoEngine.app/Contents/Helpers/nemo"
        let exec: Set<String> = [helper, "/opt/nemo", "/env/nemo"]
        let dirs: Set<String> = ["/Apps/NemoEngine.app/Contents/Resources/kernels"]
        func r(_ path: String, _ env: [String: String] = ["NEMO_ENGINE_BIN": "/env/nemo"], _ ex: Set<String>? = nil) -> ResolvedEngine? {
            EngineLocator.resolve(enginePath: path, bundleURL: bundle, environment: env,
                                  isExecutable: { (ex ?? exec).contains($0) }, isDirectory: { dirs.contains($0) })
        }
        XCTAssertEqual(r("/opt/nemo")?.source, .advanced)
        XCTAssertNil(r("/opt/missing"), "a configured path that is missing does not fall back silently")
        let b = r("")
        XCTAssertEqual(b?.source, .bundle)
        XCTAssertEqual(b?.url.path, helper)
        XCTAssertEqual(b?.kernelsDir, "/Apps/NemoEngine.app/Contents/Resources")
        XCTAssertEqual(r("", ["NEMO_ENGINE_BIN": "/env/nemo"], ["/env/nemo"])?.source, .environment)
        XCTAssertNil(r("", [:], []))
        XCTAssertNil(ServerLock().findOrphan(), "orphan adoption is P4")
    }

    // MARK: log files

    func testLogFileNamesAndPrune() throws {
        var comps = DateComponents()
        comps.year = 2026; comps.month = 12; comps.day = 18; comps.hour = 9; comps.minute = 5; comps.second = 7
        let d = Calendar.current.date(from: comps)!
        XCTAssertEqual(LogFiles.name(for: d), "engine-20261218-090507.jsonl")
        let dir = try tempDir()
        let old = dir.appendingPathComponent("engine-20261201-000000.jsonl")
        let new = dir.appendingPathComponent("engine-20261218-000000.jsonl")
        let other = dir.appendingPathComponent("notes.txt")
        for u in [old, new, other] { FileManager.default.createFile(atPath: u.path, contents: Data("x".utf8)) }
        let now = Date()
        try FileManager.default.setAttributes([.modificationDate: now.addingTimeInterval(-10 * 86400)], ofItemAtPath: old.path)
        try FileManager.default.setAttributes([.modificationDate: now.addingTimeInterval(-10 * 86400)], ofItemAtPath: other.path)
        XCTAssertEqual(LogFiles.prune(in: dir, retentionDays: 7, now: now), ["engine-20261201-000000.jsonl"])
        XCTAssertTrue(FileManager.default.fileExists(atPath: new.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: other.path), "only engine logs are pruned")
    }

    func testMemorySecretStore() throws {
        let s = MemorySecretStore()
        XCTAssertNil(s.read())
        try s.write("k")
        XCTAssertEqual(s.read(), "k")
        try s.delete()
        XCTAssertNil(s.read())
        XCTAssertTrue(Keychain.generateKey().hasPrefix("nemo-"))
        XCTAssertGreaterThanOrEqual(Keychain.generateKey().count, 36)
    }

    /// Real login-keychain round trip; opt-in (NEMO_TEST_KEYCHAIN=1) because it may prompt.
    func testKeychainRoundTrip() throws {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["NEMO_TEST_KEYCHAIN"] == "1", "set NEMO_TEST_KEYCHAIN=1")
        let k = Keychain(service: "local.nemo.engine.test-\(UUID().uuidString)", account: "api-key")
        defer { try? k.delete() }
        try k.write("one")
        XCTAssertEqual(k.read(), "one")
        try k.write("two")
        XCTAssertEqual(k.read(), "two")
        try k.delete()
        XCTAssertNil(k.read())
    }
}
