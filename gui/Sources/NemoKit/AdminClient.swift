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
    /// P4: the repo's dev real-run lock (`~/nemo-engine/.realrun.lockdir`) as the server sees it; absent on
    /// older servers (the GUI then shows nothing).
    public var devLock: DevLock?

    public struct DevLock: Sendable, Equatable, Decodable {
        /// This server holds the lock (a model is loaded and `model.respect_dev_lock` is on).
        public var held: Bool?
        public var path: String?
        /// Optional holder description (the lockdir's `owner` line), when the server reports one.
        public var owner: String?

        public init(held: Bool?, path: String?, owner: String? = nil) {
            self.held = held
            self.path = path
            self.owner = owner
        }
    }

    public struct Listen: Sendable, Equatable, Decodable {
        public var host: String
        public var port: Int
    }
    public struct Warm: Sendable, Equatable, Decodable {
        public var ok: Bool?
        public var restored: Int64?
        public var restorePct: Int64?
        public var bytes: Int64?
        public var failed: Int64?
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
        // perf-arena-automax (absent on older servers): the arena policy, the load-time budget and the
        // GPU memory picture (Metal limits, iogpu.wired_limit_mb).
        public var arenaPolicy: String?
        public var arenaRequested: Int64?
        public var arenaClampReason: String?
        public var availAtLoad: Int64?
        public var headroomAtLoad: Int64?
        public var stagingPlanned: Int64?
        public var gpuDense: Int64?
        public var gpuBound: Int64?
        public var recommendedWorkingSet: Int64?
        public var maxBufferLength: Int64?
        public var wiredLimitMb: Int64?

        public init(footprint: Int64? = nil, rss: Int64? = nil, dense: Int64? = nil, arenaCapacity: Int64? = nil,
                    arenaUsed: Int64? = nil, arenaClamped: Bool? = nil, kvUsed: Int64? = nil, kvReserved: Int64? = nil,
                    hwMemsize: Int64? = nil, arenaPolicy: String? = nil, gpuDense: Int64? = nil, gpuBound: Int64? = nil,
                    recommendedWorkingSet: Int64? = nil, wiredLimitMb: Int64? = nil) {
            self.arenaPolicy = arenaPolicy
            self.gpuDense = gpuDense
            self.gpuBound = gpuBound
            self.recommendedWorkingSet = recommendedWorkingSet
            self.wiredLimitMb = wiredLimitMb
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
        /// When the server will unload the idle model (P4 timer; contract: unix **seconds**, integer). Unix
        /// milliseconds and ISO-8601 strings are tolerated; null while no unload is scheduled (always null on
        /// P1–P3 servers, whose `timer` is "not_implemented").
        public var unloadAt: Date?
        public var timer: String?
        /// P4: a request while unloaded loads the model (true) or gets 503 (false). Absent on older servers.
        public var autoload: Bool?

        // decoded with .convertFromSnakeCase: "unload_at" arrives as "unloadAt"
        enum CodingKeys: String, CodingKey { case minutes, unloadAt, timer, autoload }

        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            minutes = try? c.decodeIfPresent(Int.self, forKey: .minutes)
            timer = try? c.decodeIfPresent(String.self, forKey: .timer)
            autoload = try? c.decodeIfPresent(Bool.self, forKey: .autoload)
            if let d = try? c.decodeIfPresent(Double.self, forKey: .unloadAt) {
                unloadAt = Date(timeIntervalSince1970: d > 1e11 ? d / 1000 : d)   // tolerate ms
            } else if let s = try? c.decodeIfPresent(String.self, forKey: .unloadAt) {
                unloadAt = ISO8601DateFormatter().date(from: s)
            } else {
                unloadAt = nil
            }
        }
        public init(minutes: Int?, unloadAt: Date?, timer: String?, autoload: Bool? = nil) {
            self.minutes = minutes
            self.unloadAt = unloadAt
            self.timer = timer
            self.autoload = autoload
        }

        /// The server runs the idle timer (P4). P1–P3 report "not_implemented".
        public var timerImplemented: Bool {
            guard let t = timer else { return false }
            return t != "not_implemented"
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

    enum CodingKeys: String, CodingKey {
        case state, reason, pid, uptimeS, build, listen, model, memory, cache, idle, queue, request, totals, configPending, devLock
    }

    /// `state` is required; every other block is optional and decoded leniently, so a field a newer
    /// server adds or reshapes hides that part of the UI instead of failing the whole poll.
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        state = try c.decode(String.self, forKey: .state)
        reason = try? c.decodeIfPresent(String.self, forKey: .reason)
        pid = try? c.decodeIfPresent(Int.self, forKey: .pid)
        uptimeS = try? c.decodeIfPresent(Int.self, forKey: .uptimeS)
        build = try? c.decodeIfPresent(String.self, forKey: .build)
        listen = try? c.decodeIfPresent(Listen.self, forKey: .listen)
        model = try? c.decodeIfPresent(Model.self, forKey: .model)
        memory = try? c.decodeIfPresent(Memory.self, forKey: .memory)
        cache = try? c.decodeIfPresent(Cache.self, forKey: .cache)
        idle = try? c.decodeIfPresent(Idle.self, forKey: .idle)
        queue = try? c.decodeIfPresent(Queue.self, forKey: .queue)
        request = try? c.decodeIfPresent(Request.self, forKey: .request)
        totals = try? c.decodeIfPresent(Totals.self, forKey: .totals)
        configPending = try? c.decodeIfPresent(Pending.self, forKey: .configPending)
        devLock = try? c.decodeIfPresent(DevLock.self, forKey: .devLock)
    }

    public init(state: String, reason: String? = nil, pid: Int? = nil, idle: Idle? = nil, queue: Queue? = nil,
                request: Request? = nil, devLock: DevLock? = nil) {
        self.state = state
        self.reason = reason
        self.pid = pid
        self.idle = idle
        self.queue = queue
        self.request = request
        self.devLock = devLock
    }

    public static func decode(_ data: Data) throws -> AdminStatus {
        let d = JSONDecoder()
        d.keyDecodingStrategy = .convertFromSnakeCase
        return try d.decode(AdminStatus.self, from: data)
    }
}

/// What a running server can do, read from its status (no version handshake exists). P4 servers run the idle
/// timer (`idle.timer` is no longer "not_implemented") and/or report `dev_lock`; per the P4 contract they also
/// read every `model.advanced.*` key and `model.respect_dev_lock` from config.json (reload tier) and accept
/// `model.slots` 2. A P1–P3 server reads only five advanced keys: the other knobs reach it as argv flags, so a
/// change needs a restart. Unknown (no status yet) = the conservative legacy answer: a restart applies
/// everything on both kinds of server.
public struct ServerCapabilities: Sendable, Equatable {
    public var p4: Bool

    public init(p4: Bool) { self.p4 = p4 }

    public init(status: AdminStatus?) {
        p4 = (status?.idle?.timerImplemented ?? false) || status?.devLock != nil
    }

    public static let legacy = ServerCapabilities(p4: false)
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

    /// The server tiers by prefix (config.cpp `tier_of`), so it reports keys it does not act on itself: any
    /// `app.*` change as "restart" (only `app.log_level` reaches the engine; the rest are GUI settings that apply
    /// at once), and any `model.*` change as "reload". On a P1–P3 server the Advanced knobs it does not read
    /// (`EngineArgs.legacyFlagOnlyConfigKeys`, passed as argv flags) only take effect when the process starts,
    /// and `model.respect_dev_lock` is stored only; a P4 server reads them all (see `ServerCapabilities`).
    /// These accessors are the tiers as the GUI must present them.
    public var engineRestartKeys: [String] { engineRestartKeys(.legacy) }
    public var engineReloadKeys: [String] { engineReloadKeys(.legacy) }
    public func engineRestartKeys(_ caps: ServerCapabilities) -> [String] {
        ConfigTiers.restart(needsRestart: needsRestart, needsReload: needsReload, caps: caps)
    }
    public func engineReloadKeys(_ caps: ServerCapabilities) -> [String] { ConfigTiers.reload(needsReload, caps: caps) }
}

/// Server-reported tiers → the tiers the GUI shows (see `ConfigPutResult`); also used for `status.config_pending`.
public enum ConfigTiers {
    public static func reload(_ needsReload: [String], caps: ServerCapabilities = .legacy) -> [String] {
        if caps.p4 { return needsReload }
        return needsReload.filter { !EngineArgs.legacyFlagOnlyConfigKeys.contains($0) && !EngineArgs.legacyStoredOnlyConfigKeys.contains($0) }
    }

    public static func restart(needsRestart: [String], needsReload: [String], caps: ServerCapabilities = .legacy) -> [String] {
        let restart = needsRestart.filter { !$0.hasPrefix("app.") || $0 == "app.log_level" }
        if caps.p4 { return restart }
        return restart + needsReload.filter { EngineArgs.legacyFlagOnlyConfigKeys.contains($0) }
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
