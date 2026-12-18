import Foundation
import Security

// Admin API client (design §5.3; actual shapes: src/server/core.cpp `status_json`,
// src/server/serve.cpp `handle_admin`, REPORT-serve.md §3 "§5.3 Admin"). Every /admin/* call
// carries `x-nemo-admin: <token>`; the token is random per launch and handed to the child in env
// NEMO_ADMIN_TOKEN. Requests go to 127.0.0.1 so the server's Host check passes.

// MARK: - models

public struct AdminStatus: Sendable, Equatable, Decodable {
    public var state: String
    public var reason: String?
    public var pid: Int?
    public var uptimeS: Int?
    public var build: String?
    public var listen: Listen?
    public var model: Model?
    public var memory: Memory?
    public var cache: Cache?
    public var idle: Idle?
    public var queue: Queue?
    public var request: Request?
    public var totals: Totals?
    public var configPending: Pending?

    public struct Listen: Sendable, Equatable, Decodable {
        public var host: String
        public var port: Int
    }
    public struct Warm: Sendable, Equatable, Decodable {
        public var ok: Bool?
        public var restored: Int64?
    }
    public struct Model: Sendable, Equatable, Decodable {
        public var loaded: Bool
        public var id: String?
        public var ctx: Int?
        public var backend: String?
        public var spec: String?
        public var loadMs: Double?
        public var warm: Warm?
        public var error: String?
    }
    public struct Memory: Sendable, Equatable, Decodable {
        public var footprint: Int64?
        public var rss: Int64?
        public var dense: Int64?
        public var arenaCapacity: Int64?
        public var arenaUsed: Int64?
        public var arenaClamped: Bool?
        public var kvUsed: Int64?
        public var kvReserved: Int64?
        public var hwMemsize: Int64?

        public init(footprint: Int64? = nil, rss: Int64? = nil, dense: Int64? = nil, arenaCapacity: Int64? = nil,
                    arenaUsed: Int64? = nil, arenaClamped: Bool? = nil, kvUsed: Int64? = nil, kvReserved: Int64? = nil,
                    hwMemsize: Int64? = nil) {
            self.footprint = footprint
            self.rss = rss
            self.dense = dense
            self.arenaCapacity = arenaCapacity
            self.arenaUsed = arenaUsed
            self.arenaClamped = arenaClamped
            self.kvUsed = kvUsed
            self.kvReserved = kvReserved
            self.hwMemsize = hwMemsize
        }
    }
    public struct Cache: Sendable, Equatable, Decodable {
        public var slot0Tokens: Int?
    }
    public struct Idle: Sendable, Equatable, Decodable {
        public var minutes: Int?
        /// When the server will unload the idle model (P4 timer). Accepts unix seconds (number) or
        /// an ISO-8601 string; null while no unload is scheduled (always null in P1: `timer` is
        /// "not_implemented").
        public var unloadAt: Date?
        public var timer: String?

        // decoded with .convertFromSnakeCase: "unload_at" arrives as "unloadAt"
        enum CodingKeys: String, CodingKey { case minutes, unloadAt, timer }

        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            minutes = try c.decodeIfPresent(Int.self, forKey: .minutes)
            timer = try c.decodeIfPresent(String.self, forKey: .timer)
            if let d = try? c.decodeIfPresent(Double.self, forKey: .unloadAt) {
                unloadAt = Date(timeIntervalSince1970: d > 1e11 ? d / 1000 : d)   // tolerate ms
            } else if let s = try? c.decodeIfPresent(String.self, forKey: .unloadAt) {
                unloadAt = ISO8601DateFormatter().date(from: s)
            } else {
                unloadAt = nil
            }
        }
        public init(minutes: Int?, unloadAt: Date?, timer: String?) {
            self.minutes = minutes
            self.unloadAt = unloadAt
            self.timer = timer
        }
    }
    public struct Queue: Sendable, Equatable, Decodable {
        public var depth: Int
        public var max: Int
    }
    public struct Request: Sendable, Equatable, Decodable {
        public var id: String
        public var api: String?
        public var phase: String            // queued | prefill | generating | done
        public var promptTokens: Int?
        public var prefillPos: Int?
        public var cachedTokens: Int?
        public var generated: Int?
        public var tokS: Double?
    }
    public struct Totals: Sendable, Equatable, Decodable {
        public var requests: Int
        public var generatedTokens: Int
        public var errors: Int
    }
    public struct Pending: Sendable, Equatable, Decodable {
        public var needsReload: [String]?
        public var needsRestart: [String]?
    }

    public static func decode(_ data: Data) throws -> AdminStatus {
        let d = JSONDecoder()
        d.keyDecodingStrategy = .convertFromSnakeCase
        return try d.decode(AdminStatus.self, from: data)
    }
}

public struct ConfigPutResult: Sendable, Equatable, Decodable {
    public struct KeyError: Sendable, Equatable, Decodable {
        public var key: String
        public var message: String
    }
    public var applied: [String]
    public var needsReload: [String]
    public var needsRestart: [String]
    public var errors: [KeyError]

    enum CodingKeys: String, CodingKey { case applied, needsReload = "needs_reload", needsRestart = "needs_restart", errors }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        applied = try c.decodeIfPresent([String].self, forKey: .applied) ?? []
        needsReload = try c.decodeIfPresent([String].self, forKey: .needsReload) ?? []
        needsRestart = try c.decodeIfPresent([String].self, forKey: .needsRestart) ?? []
        errors = try c.decodeIfPresent([KeyError].self, forKey: .errors) ?? []
    }

    /// The server tiers by prefix (config.cpp `tier_of`), so it reports two kinds of keys it does not read itself:
    /// any `app.*` change as "restart" (only `app.log_level` reaches the engine; the rest are GUI settings that
    /// apply at once), and any `model.*` change as "reload" — but the Advanced knobs the GUI passes as argv flags
    /// (`EngineArgs.flagOnlyConfigKeys`) only take effect when the process starts, and `model.respect_dev_lock`
    /// is stored only. These two accessors are the tiers as the GUI must present them.
    public var engineRestartKeys: [String] { ConfigTiers.restart(needsRestart: needsRestart, needsReload: needsReload) }
    public var engineReloadKeys: [String] { ConfigTiers.reload(needsReload) }
}

/// Server-reported tiers → the tiers the GUI shows (see `ConfigPutResult`); also used for `status.config_pending`.
public enum ConfigTiers {
    public static func reload(_ needsReload: [String]) -> [String] {
        needsReload.filter { !EngineArgs.flagOnlyConfigKeys.contains($0) && !EngineArgs.storedOnlyConfigKeys.contains($0) }
    }

    public static func restart(needsRestart: [String], needsReload: [String]) -> [String] {
        needsRestart.filter { !$0.hasPrefix("app.") || $0 == "app.log_level" }
            + needsReload.filter { EngineArgs.flagOnlyConfigKeys.contains($0) }
    }
}

/// One `/admin/events` SSE event (`event: <type>` + `data: <json>`).
public struct AdminEvent: Sendable, Equatable {
    public let type: String
    public let data: JSONValue

    public init(type: String, data: JSONValue) {
        self.type = type
        self.data = data
    }

    /// `state` events: the server state name.
    public var state: String? { type == "state" ? data["state"]?.stringValue : nil }
    /// `load_phase` events: the engine load mark (ws_open, bind_weights, restore_wait, …).
    public var loadPhase: (phase: String, atMs: Double, ms: Double)? {
        guard type == "load_phase", let p = data["phase"]?.stringValue else { return nil }
        return (p, data["at_ms"]?.doubleValue ?? 0, data["ms"]?.doubleValue ?? 0)
    }
}

/// Incremental SSE parser (text/event-stream): lines → events on the blank line; comments
/// (`: ping`) are skipped; multi-line `data:` joins with "\n". Non-JSON data is kept as a string.
public struct SSEParser: Sendable {
    private var split = LineSplitter()
    private var event = ""
    private var data: [String] = []

    public init() {}

    public mutating func feed(_ chunk: Data) -> [AdminEvent] {
        var out: [AdminEvent] = []
        for line in split.feed(chunk) {
            if let e = take(line) { out.append(e) }
        }
        return out
    }

    public mutating func feed(_ text: String) -> [AdminEvent] { feed(Data(text.utf8)) }

    private mutating func take(_ line: String) -> AdminEvent? {
        if line.isEmpty {
            defer {
                event = ""
                data = []
            }
            guard !data.isEmpty else { return nil }
            let payload = data.joined(separator: "\n")
            let v = (try? JSONValue.parse(payload)) ?? .string(payload)
            return AdminEvent(type: event.isEmpty ? "message" : event, data: v)
        }
        if line.hasPrefix(":") { return nil }
        let (field, value): (Substring, Substring)
        if let c = line.firstIndex(of: ":") {
            field = line[..<c]
            var v = line[line.index(after: c)...]
            if v.first == " " { v = v.dropFirst() }
            value = v
        } else {
            field = line[...]
            value = ""
        }
        switch field {
        case "event": event = String(value)
        case "data": data.append(String(value))
        default: break
        }
        return nil
    }
}

/// Result of the Clients-tab "Test" (a 1-token request).
public struct TestResult: Sendable, Equatable {
    public let ok: Bool
    public let httpStatus: Int
    public let latencyMs: Double
    public let message: String
}

public struct AdminError: Error, CustomStringConvertible, Sendable, Equatable {
    public let status: Int        // HTTP status (0 = transport error)
    public let message: String
    public var description: String { status == 0 ? message : "HTTP \(status): \(message)" }
}

// MARK: - client

public struct AdminClient: Sendable {
    public let baseURL: URL
    public let adminToken: String
    public let apiKey: String?
    public let session: URLSession

    public init(host: String = "127.0.0.1", port: Int, adminToken: String, apiKey: String? = nil, session: URLSession? = nil) {
        // The admin API checks Host (127.0.0.1 / localhost only): the GUI always talks to the
        // loopback address, also when the server binds a LAN address.
        _ = host
        self.baseURL = URL(string: "http://127.0.0.1:\(port)")!
        self.adminToken = adminToken
        self.apiKey = apiKey
        if let s = session {
            self.session = s
        } else {
            let cfg = URLSessionConfiguration.ephemeral
            cfg.timeoutIntervalForRequest = 30
            cfg.timeoutIntervalForResource = 24 * 3600
            cfg.connectionProxyDictionary = [:]   // never route loopback through a proxy
            cfg.httpMaximumConnectionsPerHost = 8
            self.session = URLSession(configuration: cfg)
        }
    }

    // ---- low level
    func request(_ method: String, _ path: String, body: Data? = nil, admin: Bool = true, timeout: TimeInterval = 15) -> URLRequest {
        var r = URLRequest(url: URL(string: path, relativeTo: baseURL)!)
        r.httpMethod = method
        r.timeoutInterval = timeout
        if admin { r.setValue(adminToken, forHTTPHeaderField: "x-nemo-admin") }
        if let b = body {
            r.httpBody = b
            r.setValue("application/json", forHTTPHeaderField: "content-type")
        }
        return r
    }

    func send(_ r: URLRequest) async throws -> (Int, Data) {
        do {
            let (d, resp) = try await session.data(for: r)
            return ((resp as? HTTPURLResponse)?.statusCode ?? 0, d)
        } catch {
            throw AdminError(status: 0, message: error.localizedDescription)
        }
    }

    static func errorMessage(_ data: Data) -> String {
        if let v = try? JSONValue.parse(data) {
            if let m = v["error"]?["message"]?.stringValue { return m }
            if let m = v["message"]?.stringValue { return m }
        }
        return String(decoding: data.prefix(300), as: UTF8.self)
    }

    func expectOK(_ r: URLRequest, accept: Set<Int> = [200, 202]) async throws -> Data {
        let (st, d) = try await send(r)
        guard accept.contains(st) else { throw AdminError(status: st, message: Self.errorMessage(d)) }
        return d
    }

    // ---- endpoints
    /// `GET /health` (no auth) → state name.
    public func health() async throws -> String {
        let d = try await expectOK(request("GET", "/health", admin: false, timeout: 3), accept: [200])
        return (try? JSONValue.parse(d))?["state"]?.stringValue ?? "unknown"
    }

    public func status() async throws -> AdminStatus {
        let d = try await expectOK(request("GET", "/admin/status", timeout: 5), accept: [200])
        do { return try AdminStatus.decode(d) } catch { throw AdminError(status: 200, message: "bad status JSON: \(error)") }
    }

    public func config() async throws -> JSONValue {
        try JSONValue.parse(try await expectOK(request("GET", "/admin/config"), accept: [200]))
    }

    /// `PUT /admin/config` with the whole document. 200 = applied (live) and reported tiers;
    /// 400 = `errors[]`, nothing applied — both come back as a result, not a throw.
    public func putConfig(_ doc: JSONValue) async throws -> ConfigPutResult {
        let (st, d) = try await send(request("PUT", "/admin/config", body: doc.compactData))
        guard st == 200 || st == 400 else { throw AdminError(status: st, message: Self.errorMessage(d)) }
        do { return try JSONDecoder().decode(ConfigPutResult.self, from: d) } catch {
            throw AdminError(status: st, message: "bad config response: \(error)")
        }
    }

    /// 202 started, 200 already loaded; 409 while stopping.
    public func load() async throws { _ = try await expectOK(request("POST", "/admin/load")) }

    /// 409 while a request is active unless `force` (cancels it).
    public func unload(force: Bool = false) async throws {
        _ = try await expectOK(request("POST", "/admin/unload", body: force ? Data(#"{"force":true}"#.utf8) : nil))
    }

    public func shutdown() async throws { _ = try await expectOK(request("POST", "/admin/shutdown")) }

    /// Returns the cancelled request id (nil when nothing was running).
    @discardableResult
    public func cancel() async throws -> String? {
        let d = try await expectOK(request("POST", "/admin/cancel"), accept: [200])
        return (try? JSONValue.parse(d))?["cancelled"]?.stringValue
    }

    public func resetCache() async throws { _ = try await expectOK(request("POST", "/admin/reset-cache"), accept: [200]) }

    /// `GET /admin/logs?tail=N` → the ring lines (JSONL objects; non-JSON lines as strings).
    public func logs(tail: Int = 200) async throws -> [JSONValue] {
        let d = try await expectOK(request("GET", "/admin/logs?tail=\(max(0, tail))"), accept: [200])
        return (try JSONValue.parse(d))["lines"]?.arrayValue ?? []
    }

    /// `GET /admin/events` as an async stream (URLSession bytes). Ends when the server closes the
    /// stream (shutdown, or a dropped slow subscriber — the caller re-reads /admin/status and
    /// reconnects).
    public func events() -> AsyncThrowingStream<AdminEvent, Error> {
        let r = request("GET", "/admin/events", timeout: 24 * 3600)
        let s = session
        return AsyncThrowingStream { cont in
            let task = Task {
                do {
                    let (bytes, resp) = try await s.bytes(for: r)
                    let st = (resp as? HTTPURLResponse)?.statusCode ?? 0
                    guard st == 200 else { throw AdminError(status: st, message: "events stream refused") }
                    var p = SSEParser()
                    var buf = Data()
                    buf.reserveCapacity(4096)
                    for try await b in bytes {
                        buf.append(b)
                        if b == 0x0A {
                            for e in p.feed(buf) { cont.yield(e) }
                            buf.removeAll(keepingCapacity: true)
                        }
                    }
                    if !buf.isEmpty { for e in p.feed(buf) { cont.yield(e) } }
                    cont.finish()
                } catch {
                    cont.finish(throwing: error)
                }
            }
            cont.onTermination = { _ in task.cancel() }
        }
    }

    // ---- public API probes (Clients tab "Test")

    /// A 1-token OpenAI chat request (what the OpenAI-style clients send).
    public func testChat(model: String = "nemochonk-nano", timeout: TimeInterval = 120) async -> TestResult {
        let body: JSONValue = [
            "model": .string(model), "max_tokens": 1, "temperature": 0,
            "messages": [["role": "user", "content": "Hi"]],
        ]
        var r = request("POST", "/v1/chat/completions", body: body.compactData, admin: false, timeout: timeout)
        r.setValue("Bearer \(apiKey ?? "nemo-local")", forHTTPHeaderField: "authorization")
        return await probe(r) { v in
            let fin = v["choices"]?.arrayValue?.first?["finish_reason"]?.stringValue ?? "?"
            let n = v["usage"]?["completion_tokens"]?.intValue ?? 0
            return "\(n) token(s), finish_reason \(fin)"
        }
    }

    /// A 1-token Anthropic messages request (Claude Code). Before P2 the server answers 404.
    public func testMessages(model: String = "nemochonk-nano", timeout: TimeInterval = 120) async -> TestResult {
        let body: JSONValue = [
            "model": .string(model), "max_tokens": 1,
            "messages": [["role": "user", "content": "Hi"]],
        ]
        var r = request("POST", "/v1/messages", body: body.compactData, admin: false, timeout: timeout)
        r.setValue(apiKey ?? "nemo-local", forHTTPHeaderField: "x-api-key")
        r.setValue("2023-06-01", forHTTPHeaderField: "anthropic-version")
        let res = await probe(r) { v in "stop_reason \(v["stop_reason"]?.stringValue ?? "?")" }
        if res.httpStatus == 404 {
            return TestResult(ok: false, httpStatus: 404, latencyMs: res.latencyMs,
                              message: "This server build has no Anthropic API yet (/v1/messages lands in P2)")
        }
        return res
    }

    /// `GET /v1/models` (curl card).
    public func testModels() async -> TestResult {
        var r = request("GET", "/v1/models", admin: false, timeout: 10)
        r.setValue("Bearer \(apiKey ?? "nemo-local")", forHTTPHeaderField: "authorization")
        return await probe(r) { v in "models: " + (v["data"]?.arrayValue?.compactMap { $0["id"]?.stringValue }.joined(separator: ", ") ?? "?") }
    }

    private func probe(_ r: URLRequest, describe: (JSONValue) -> String) async -> TestResult {
        let t0 = Date()
        do {
            let (st, d) = try await send(r)
            let ms = Date().timeIntervalSince(t0) * 1000
            if st == 200, let v = try? JSONValue.parse(d) {
                return TestResult(ok: true, httpStatus: st, latencyMs: ms, message: describe(v))
            }
            return TestResult(ok: false, httpStatus: st, latencyMs: ms, message: Self.errorMessage(d))
        } catch {
            return TestResult(ok: false, httpStatus: 0, latencyMs: Date().timeIntervalSince(t0) * 1000, message: "\(error)")
        }
    }
}

/// A fresh random admin token per launch (design §5.3).
public func makeAdminToken() -> String {
    var bytes = [UInt8](repeating: 0, count: 24)
    _ = SecRandomCopyBytes(kSecRandomDefault, bytes.count, &bytes)
    return bytes.map { String(format: "%02x", $0) }.joined()
}
