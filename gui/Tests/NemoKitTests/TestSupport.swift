import Foundation
import XCTest

/// Repository files the tests cross-check against (sources and docs only — never weights).
enum Repo {
    /// gui/Tests/NemoKitTests/TestSupport.swift → repo root
    static let root: URL = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()

    static func text(_ rel: String) throws -> String {
        try String(contentsOf: root.appendingPathComponent(rel), encoding: .utf8)
    }

    /// The fenced code blocks of a markdown file between two headings (in order).
    static func codeBlocks(_ rel: String, from start: String, to end: String) throws -> [(lang: String, text: String)] {
        let all = try text(rel)
        guard let a = all.range(of: start) else { throw NSError(domain: "Repo", code: 1, userInfo: [NSLocalizedDescriptionKey: "no \(start)"]) }
        let rest = all[a.upperBound...]
        let b = rest.range(of: end)?.lowerBound ?? rest.endIndex
        var out: [(String, String)] = []
        var lang: String?
        var cur = ""
        for line in rest[..<b].split(separator: "\n", omittingEmptySubsequences: false) {
            if line.hasPrefix("```") {
                if let l = lang {
                    out.append((l, cur))
                    lang = nil
                    cur = ""
                } else {
                    lang = String(line.dropFirst(3))
                }
            } else if lang != nil {
                cur += line + "\n"
            }
        }
        return out
    }

    /// Body of a C++ function: from `signature` to the first line that is exactly "}".
    static func cppFunction(_ rel: String, signature: String) throws -> String {
        let all = try text(rel)
        guard let a = all.range(of: signature) else { throw NSError(domain: "Repo", code: 2, userInfo: [NSLocalizedDescriptionKey: "no \(signature)"]) }
        let rest = all[a.lowerBound...]
        let b = rest.range(of: "\n}\n")?.upperBound ?? rest.endIndex
        return String(rest[..<b])
    }

    /// `a == "--flag"` comparisons in a C++ function → flag → takes a value (a `val()` /
    /// `val_keep` call before the next comparison).
    static func flags(in body: String) -> [String: Bool] {
        var out: [String: Bool] = [:]
        let pat = try! NSRegularExpression(pattern: #"a == "(-{1,2}[a-z0-9-]+)""#)
        let ns = body as NSString
        let ms = pat.matches(in: body, range: NSRange(location: 0, length: ns.length))
        for (i, m) in ms.enumerated() {
            let flag = ns.substring(with: m.range(at: 1))
            let from = m.range.location + m.range.length
            let to = i + 1 < ms.count ? ms[i + 1].range.location : ns.length
            let seg = ns.substring(with: NSRange(location: from, length: to - from))
            out[flag] = seg.contains("val()") || seg.contains("val_keep")
        }
        return out
    }
}

func tempDir(_ name: String = #function) throws -> URL {
    let d = FileManager.default.temporaryDirectory.appendingPathComponent("nemokit-\(UUID().uuidString.prefix(8))-\(name.prefix(20))")
    try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
    return d
}

/// A minimal HTTP/1.1 server on 127.0.0.1:<ephemeral> for probes that go through a real socket (the orphan
/// scan's /health and /admin/status). One request per connection (`Connection: close`).
final class StubHTTPServer: @unchecked Sendable {
    struct Request: Sendable {
        let method: String
        let path: String
        let headers: [String: String]   // lower-cased names
    }

    let port: Int
    private let fd: Int32
    private let handler: @Sendable (Request) -> (Int, [String: String], String)
    private let lock = NSLock()
    private var stopped = false
    private var log: [Request] = []
    private var thread: Thread?

    convenience init(_ handler: @escaping @Sendable (Request) -> (Int, String)) throws {
        try self.init(withHeaders: { r in
            let (st, body) = handler(r)
            return (st, [:], body)
        })
    }

    /// A handler that also returns extra response headers (e.g. `Location` for a redirect).
    init(withHeaders handler: @escaping @Sendable (Request) -> (Int, [String: String], String)) throws {
        self.handler = handler
        let sock = socket(AF_INET, SOCK_STREAM, 0)
        guard sock >= 0 else { throw NSError(domain: "stub", code: 1) }
        var one: Int32 = 1
        setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &one, socklen_t(MemoryLayout<Int32>.size))
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = 0
        inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr)
        let ok = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { Darwin.bind(sock, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) }
        }
        guard ok == 0, Darwin.listen(sock, 16) == 0 else {
            close(sock)
            throw NSError(domain: "stub", code: 2)
        }
        var len = socklen_t(MemoryLayout<sockaddr_in>.size)
        _ = withUnsafeMutablePointer(to: &addr) { $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { getsockname(sock, $0, &len) } }
        fd = sock
        port = Int(UInt16(bigEndian: addr.sin_port))
        let t = Thread { [weak self] in self?.loop() }
        thread = t
        t.start()
    }

    deinit { stop() }

    var requests: [Request] { lock.withLock { log } }

    func stop() {
        let first: Bool = lock.withLock {
            defer { stopped = true }
            return !stopped
        }
        if first { close(fd) }
    }

    private func loop() {
        while !lock.withLock({ stopped }) {
            var p = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
            let r = poll(&p, 1, 100)
            if r <= 0 { continue }
            let c = accept(fd, nil, nil)
            if c < 0 { continue }
            var one: Int32 = 1   // a client that timed out must not SIGPIPE the test runner
            setsockopt(c, SOL_SOCKET, SO_NOSIGPIPE, &one, socklen_t(MemoryLayout<Int32>.size))
            serve(c)
            close(c)
        }
    }

    private func serve(_ c: Int32) {
        var buf = [UInt8]()
        var tmp = [UInt8](repeating: 0, count: 4096)
        let end: [UInt8] = [13, 10, 13, 10]
        while buf.count < 65536 {
            let n = read(c, &tmp, tmp.count)
            if n <= 0 { break }
            buf += tmp[0..<n]
            if buf.count >= 4, (0...(buf.count - 4)).contains(where: { Array(buf[$0..<$0 + 4]) == end }) { break }
        }
        let text = String(decoding: buf, as: UTF8.self)
        let lines = text.components(separatedBy: "\r\n")
        let first = (lines.first ?? "").split(separator: " ")
        var headers: [String: String] = [:]
        for l in lines.dropFirst() {
            guard let i = l.firstIndex(of: ":") else { continue }
            headers[l[..<i].lowercased()] = l[l.index(after: i)...].trimmingCharacters(in: .whitespaces)
        }
        let req = Request(method: first.count > 0 ? String(first[0]) : "", path: first.count > 1 ? String(first[1]) : "", headers: headers)
        lock.withLock { log.append(req) }
        let (st, extra, body) = handler(req)
        let b = Data(body.utf8)
        let more = extra.map { "\($0.key): \($0.value)\r\n" }.joined()
        let head = "HTTP/1.1 \(st) X\r\nContent-Type: application/json\r\nContent-Length: \(b.count)\r\n\(more)Connection: close\r\n\r\n"
        let out = Data(head.utf8) + b
        out.withUnsafeBytes { p in _ = write(c, p.baseAddress, p.count) }
    }
}
