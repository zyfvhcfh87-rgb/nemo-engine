import Foundation

/// Log lines for the Logs tab: stderr of the child, non-lifecycle stdout, and the diag lines the
/// server pushes as `log` / `warn` events (plus the `/admin/logs` backfill). Rendered as plain
/// text only (design §8: model output is untrusted text).
public struct LogEntry: Sendable, Equatable, Identifiable {
    public enum Level: Int, Sendable, Comparable, CaseIterable {
        case debug = 0, info, warn, error
        public static func < (a: Level, b: Level) -> Bool { a.rawValue < b.rawValue }
        public var name: String { ["debug", "info", "warn", "error"][rawValue] }
    }
    public enum Source: String, Sendable { case stderr, stdout, server, app }

    public let id: Int
    public let date: Date
    public let level: Level
    public let source: Source
    public let text: String

    public init(id: Int, date: Date, level: Level, source: Source, text: String) {
        self.id = id
        self.date = date
        self.level = level
        self.source = source
        self.text = text
    }

    /// One line → entry. JSONL diag lines (`{"t":…,"ev":"…","lvl":"warn","msg":"…",…}`) become
    /// "ev: msg  {rest}"; anything else is kept verbatim (stderr lines are warn: the engine mirrors
    /// warnings and errors there).
    public static func parse(_ line: String, source: Source, id: Int, date: Date = Date()) -> LogEntry {
        let t = line.trimmingCharacters(in: .whitespacesAndNewlines)
        if t.hasPrefix("{"), let v = try? JSONValue.parse(t), let o = v.objectValue {
            return LogEntry(id: id, date: date, level: level(of: o, fallback: .info), source: source, text: render(o))
        }
        let lv: Level = source == .stderr ? (t.lowercased().contains("error") ? .error : .warn) : .info
        return LogEntry(id: id, date: date, level: lv, source: source, text: line)
    }

    public static func fromJSON(_ v: JSONValue, source: Source, id: Int, date: Date = Date()) -> LogEntry {
        guard let o = v.objectValue else { return LogEntry(id: id, date: date, level: .info, source: source, text: v.stringValue ?? v.serialized(pretty: false)) }
        return LogEntry(id: id, date: date, level: level(of: o, fallback: .info), source: source, text: render(o))
    }

    static func level(of o: JSONObject, fallback: Level) -> Level {
        switch o["lvl"]?.stringValue {
        case "debug": return .debug
        case "info": return .info
        case "warn": return .warn
        case "error": return .error
        default: return fallback
        }
    }

    static func render(_ o: JSONObject) -> String {
        let ev = o["ev"]?.stringValue ?? "log"
        var rest = JSONObject()
        for m in o.members where !["t", "ev", "lvl", "msg"].contains(m.key) { rest[m.key] = m.value }
        var s = ev
        if let msg = o["msg"]?.stringValue, !msg.isEmpty { s += ": " + msg }
        if !rest.isEmpty { s += "  " + JSONValue.object(rest).serialized(pretty: false) }
        return s
    }
}

/// Bounded ring of log entries with duplicate suppression (the `/admin/logs` backfill and the
/// live `log` events can carry the same line).
public struct LogBuffer: Sendable {
    public private(set) var entries: [LogEntry] = []
    public let capacity: Int
    private var nextID = 0
    private var recent: [String] = []
    private var recentSet: Set<String> = []

    public init(capacity: Int = 5000) { self.capacity = capacity }

    /// Appends unless `key` (the raw line) was seen among the last 1 000 keyed lines.
    @discardableResult
    public mutating func append(_ make: (Int) -> LogEntry, dedupeKey key: String? = nil) -> Bool {
        if let k = key {
            if recentSet.contains(k) { return false }
            recent.append(k)
            recentSet.insert(k)
            if recent.count > 1000 { recentSet.remove(recent.removeFirst()) }
        }
        entries.append(make(nextID))
        nextID += 1
        if entries.count > capacity { entries.removeFirst(entries.count - capacity) }
        return true
    }

    public mutating func clear() {
        entries.removeAll()
        recent.removeAll()
        recentSet.removeAll()
    }

    public func filtered(minLevel: LogEntry.Level, search: String = "") -> [LogEntry] {
        entries.filter { $0.level >= minLevel && (search.isEmpty || $0.text.localizedCaseInsensitiveContains(search)) }
    }
}

/// The last finished request (Dashboard), from a `request_end` event.
public struct RequestSummary: Sendable, Equatable {
    public let id: String
    public let finish: String
    public let promptTokens: Int
    public let cachedTokens: Int
    public let generated: Int
    public let ttftMs: Double
    public let decodeTokS: Double
    public let totalMs: Double
    public let error: String?
    public let at: Date

    public init?(event e: AdminEvent, at: Date = Date()) {
        guard e.type == "request_end" else { return nil }
        let d = e.data
        id = d["id"]?.stringValue ?? "?"
        finish = d["finish"]?.stringValue ?? "?"
        promptTokens = Int(d["prompt_tokens"]?.intValue ?? 0)
        cachedTokens = Int(d["cached_tokens"]?.intValue ?? 0)
        generated = Int(d["generated"]?.intValue ?? 0)
        ttftMs = d["ttft_ms"]?.doubleValue ?? 0
        decodeTokS = d["decode_tok_s"]?.doubleValue ?? 0
        totalMs = d["total_ms"]?.doubleValue ?? 0
        error = d["error"]?.stringValue
        self.at = at
    }
}
