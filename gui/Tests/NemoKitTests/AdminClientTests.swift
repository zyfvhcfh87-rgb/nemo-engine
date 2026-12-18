import XCTest

@testable import NemoKit

/// Fixtures: the §5.3 status example (design), the shape the P1 server really sends
/// (src/server/core.cpp status_json), PUT /admin/config answers and /admin/events frames.
final class AdminClientTests: XCTestCase {
    static let serverStatus = #"""
    {"state":"ready","reason":null,"pid":4242,"uptime_s":12,"build":"d7028a0","listen":{"host":"127.0.0.1","port":6366},
     "model":{"loaded":true,"id":"nemochonk-nano","ctx":1048576,"backend":"metal","spec":"off","load_ms":5830.5,
              "warm":{"ok":true,"restored":7086},"error":null},
     "memory":{"footprint":31200000000,"rss":41600000000,"dense":13660000000,"arena_capacity":20401094656,
               "arena_used":19000000000,"arena_clamped":false,"kv_used":84300000,"kv_reserved":6228541440,"hw_memsize":68719476736},
     "cache":{"slot0_tokens":20480},"idle":{"minutes":15,"unload_at":null,"timer":"not_implemented"},"queue":{"depth":0,"max":4},
     "request":null,"totals":{"requests":37,"generated_tokens":51234,"errors":0},
     "config_pending":{"needs_reload":["model.ctx"],"needs_restart":[]}}
    """#

    func testDecodesTheDesignExample() throws {
        let b = try Repo.codeBlocks("docs/design-gui-app.md", from: "### 5.3 Admin API", to: "### 5.4")
        let json = try XCTUnwrap(b.first(where: { $0.lang == "json" })).text
        let s = try AdminStatus.decode(Data(json.utf8))
        XCTAssertEqual(s.state, "busy")
        XCTAssertEqual(s.listen?.port, 6366)
        XCTAssertEqual(s.model?.ctx, 131072)
        XCTAssertEqual(s.model?.warm?.restored, 7086)
        XCTAssertEqual(s.memory?.arenaCapacity, 25_769_803_776)
        XCTAssertEqual(s.request?.phase, "generating")
        XCTAssertEqual(s.request?.generated, 412)
        XCTAssertEqual(s.request?.tokS ?? 0, 74.1, accuracy: 1e-9)
        XCTAssertEqual(s.totals?.generatedTokens, 51234)
        XCTAssertEqual(s.configPending?.needsReload, ["model.ctx"])
        XCTAssertNil(s.idle?.unloadAt)
    }

    func testDecodesTheServerShape() throws {
        let s = try AdminStatus.decode(Data(Self.serverStatus.utf8))
        XCTAssertEqual(s.state, "ready")
        XCTAssertNil(s.reason)
        XCTAssertNil(s.request)
        XCTAssertNil(s.model?.error)
        XCTAssertEqual(s.model?.loadMs ?? 0, 5830.5, accuracy: 1e-9)
        XCTAssertEqual(s.idle?.timer, "not_implemented")
        XCTAssertEqual(s.configPending?.needsRestart, [])
        // P4: unload_at as unix seconds (or ms) or ISO-8601
        let t = try AdminStatus.decode(Data(Self.serverStatus.replacingOccurrences(of: #""unload_at":null"#, with: #""unload_at":1766100000"#).utf8))
        XCTAssertEqual(t.idle?.unloadAt, Date(timeIntervalSince1970: 1_766_100_000))
        let ms = try AdminStatus.decode(Data(Self.serverStatus.replacingOccurrences(of: #""unload_at":null"#, with: #""unload_at":1766100000123"#).utf8))
        XCTAssertEqual(ms.idle?.unloadAt?.timeIntervalSince1970 ?? 0, 1_766_100_000.123, accuracy: 0.001)
        let iso = try AdminStatus.decode(Data(Self.serverStatus.replacingOccurrences(of: #""unload_at":null"#, with: #""unload_at":"2026-12-18T22:00:00Z""#).utf8))
        XCTAssertEqual(iso.idle?.unloadAt, ISO8601DateFormatter().date(from: "2026-12-18T22:00:00Z"))
    }

    func testConfigPutResults() throws {
        let ok = try JSONDecoder().decode(ConfigPutResult.self, from: Data(
            #"{"applied":["gen.temperature"],"needs_reload":["model.ctx"],"needs_restart":["network.port","app.launch_at_login","app.log_level"],"errors":[]}"#.utf8))
        XCTAssertEqual(ok.applied, ["gen.temperature"])
        XCTAssertEqual(ok.needsReload, ["model.ctx"])
        XCTAssertEqual(ok.engineRestartKeys, ["network.port", "app.log_level"], "GUI-only app.* keys need no server restart")
        XCTAssertEqual(ok.engineReloadKeys, ["model.ctx"])
        // the server tiers every model.* key as reload; argv-flag knobs need a restart, stored-only keys neither
        let adv = try JSONDecoder().decode(ConfigPutResult.self, from: Data(
            #"{"needs_reload":["model.advanced.io_threads","model.advanced.stall_factor","model.respect_dev_lock"],"needs_restart":[]}"#.utf8))
        XCTAssertEqual(adv.engineReloadKeys, ["model.advanced.io_threads"])
        XCTAssertEqual(adv.engineRestartKeys, ["model.advanced.stall_factor"])
        // a P4 server reads every advanced key and respect_dev_lock: all of them are reload, as the server says
        let p4 = ServerCapabilities(p4: true)
        XCTAssertEqual(adv.engineReloadKeys(p4), ["model.advanced.io_threads", "model.advanced.stall_factor", "model.respect_dev_lock"])
        XCTAssertEqual(adv.engineRestartKeys(p4), [])
        XCTAssertEqual(ok.engineRestartKeys(p4), ["network.port", "app.log_level"], "GUI-only app.* keys: no restart on P4 either")
        XCTAssertEqual(ConfigTiers.reload(["model.slots"], caps: p4), ["model.slots"])
        XCTAssertEqual(ConfigTiers.reload(["model.slots"]), ["model.slots"], "slots is a reload key on any server")
        let bad = try JSONDecoder().decode(ConfigPutResult.self, from: Data(
            #"{"applied":[],"needs_reload":[],"needs_restart":[],"errors":[{"key":"model.ctx","message":"must be in 2048..1048576"}]}"#.utf8))
        XCTAssertEqual(bad.errors, [.init(key: "model.ctx", message: "must be in 2048..1048576")])
    }

    func testSSEParser() {
        var p = SSEParser()
        let stream = "event: state\ndata: {\"state\":\"loading\",\"reason\":null}\n\n" + ": ping\n\n"
            + "event: load_phase\ndata: {\"phase\":\"bind_weights\",\"at_ms\":120.5,\"ms\":80}\n\n"
            + "event: request_progress\ndata: {\"id\":\"req_1\",\"phase\":\"prefill\",\"prompt_tokens\":20480,\"prefill_pos\":3200,\"cached_tokens\":0,\"generated\":0,\"tok_s\":0}\n\n"
            + "event: log\r\ndata: {\"ev\":\"x\",\r\ndata: \"lvl\":\"info\"}\r\n\r\n"
        // feed in awkward chunks (mid-line, mid-CRLF)
        var events: [AdminEvent] = []
        let bytes = Array(stream.utf8)
        var i = 0
        let sizes = [3, 17, 1, 40, 9, 2, 64]
        var k = 0
        while i < bytes.count {
            let n = min(sizes[k % sizes.count], bytes.count - i)
            events += p.feed(Data(bytes[i..<i + n]))
            i += n
            k += 1
        }
        XCTAssertEqual(events.map(\.type), ["state", "load_phase", "request_progress", "log"])
        XCTAssertEqual(events[0].state, "loading")
        XCTAssertEqual(events[1].loadPhase?.phase, "bind_weights")
        XCTAssertEqual(events[1].loadPhase?.atMs, 120.5)
        XCTAssertEqual(events[2].data["prefill_pos"], 3200)
        XCTAssertEqual(events[3].data["lvl"], "info", "multi-line data joined with \\n")
        XCTAssertNil(events[2].state)
    }

    // MARK: request formation (URLProtocol stub — no network)

    func testRequestsCarryTokenAndShapes() async throws {
        StubProtocol.reset()
        let cfg = URLSessionConfiguration.ephemeral
        cfg.protocolClasses = [StubProtocol.self]
        let session = URLSession(configuration: cfg)
        let c = AdminClient(port: 6366, adminToken: "tok123", apiKey: "sk-test", session: session)

        StubProtocol.respond = { r in (200, Data(Self.serverStatus.utf8)) }
        let s = try await c.status()
        XCTAssertEqual(s.state, "ready")
        var r = try XCTUnwrap(StubProtocol.last)
        XCTAssertEqual(r.url?.absoluteString, "http://127.0.0.1:6366/admin/status")
        XCTAssertEqual(r.value(forHTTPHeaderField: "x-nemo-admin"), "tok123")

        StubProtocol.respond = { _ in (400, Data(#"{"applied":[],"needs_reload":[],"needs_restart":[],"errors":[{"key":"gen.top_p","message":"out of range"}]}"#.utf8)) }
        let put = try await c.putConfig(["gen": ["top_p": 0]])
        XCTAssertEqual(put.errors.first?.key, "gen.top_p")
        r = try XCTUnwrap(StubProtocol.last)
        XCTAssertEqual(r.httpMethod, "PUT")
        XCTAssertEqual(StubProtocol.lastBody, Data(#"{"gen":{"top_p":0}}"#.utf8))

        StubProtocol.respond = { _ in (202, Data(#"{"status":"unloading","message":""}"#.utf8)) }
        try await c.unload(force: true)
        XCTAssertEqual(StubProtocol.last?.url?.path, "/admin/unload")
        XCTAssertEqual(StubProtocol.lastBody, Data(#"{"force":true}"#.utf8))

        StubProtocol.respond = { _ in (409, Data(#"{"status":"error","message":"a request is active"}"#.utf8)) }
        do {
            try await c.unload()
            XCTFail("409 must throw")
        } catch let e as AdminError {
            XCTAssertEqual(e.status, 409)
            XCTAssertEqual(e.message, "a request is active")
        }

        StubProtocol.respond = { _ in (200, Data(#"{"lines":[{"ev":"listening","lvl":"info"},"raw"]}"#.utf8)) }
        let logs = try await c.logs(tail: 50)
        XCTAssertEqual(logs.count, 2)
        XCTAssertEqual(StubProtocol.last?.url?.query, "tail=50")

        StubProtocol.respond = { _ in (200, Data(#"{"id":"chatcmpl-1","choices":[{"index":0,"message":{"role":"assistant","content":"H"},"finish_reason":"length"}],"usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6}}"#.utf8)) }
        let t = await c.testChat()
        XCTAssertTrue(t.ok, t.message)
        XCTAssertEqual(t.message, "1 token(s), finish_reason length")
        r = try XCTUnwrap(StubProtocol.last)
        XCTAssertNil(r.value(forHTTPHeaderField: "x-nemo-admin"), "the admin token never goes to /v1")
        XCTAssertEqual(r.value(forHTTPHeaderField: "authorization"), "Bearer sk-test")
        let body = try JSONValue.parse(try XCTUnwrap(StubProtocol.lastBody))
        XCTAssertEqual(body["max_tokens"], 1)

        StubProtocol.respond = { _ in (404, Data(#"{"error":{"message":"Unknown route: POST /v1/messages","type":"invalid_request_error"}}"#.utf8)) }
        let m = await c.testMessages()
        XCTAssertFalse(m.ok)
        XCTAssertTrue(m.message.contains("P2"))
    }

    func testAdminTokenIsRandom() {
        let a = makeAdminToken(), b = makeAdminToken()
        XCTAssertEqual(a.count, 48)
        XCTAssertNotEqual(a, b)
    }
}

/// Records requests and answers with a canned response.
final class StubProtocol: URLProtocol, @unchecked Sendable {
    nonisolated(unsafe) static var respond: (URLRequest) -> (Int, Data) = { _ in (500, Data()) }
    nonisolated(unsafe) static var last: URLRequest?
    nonisolated(unsafe) static var lastBody: Data?

    static func reset() {
        last = nil
        lastBody = nil
    }

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        Self.last = request
        if let b = request.httpBody {
            Self.lastBody = b
        } else if let s = request.httpBodyStream {
            s.open()
            var d = Data()
            var buf = [UInt8](repeating: 0, count: 4096)
            while s.hasBytesAvailable {
                let n = s.read(&buf, maxLength: buf.count)
                if n <= 0 { break }
                d.append(buf, count: n)
            }
            s.close()
            Self.lastBody = d
        } else {
            Self.lastBody = nil
        }
        let (st, data) = Self.respond(request)
        let resp = HTTPURLResponse(url: request.url!, statusCode: st, httpVersion: "HTTP/1.1", headerFields: ["content-type": "application/json"])!
        client?.urlProtocol(self, didReceive: resp, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: data)
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}
