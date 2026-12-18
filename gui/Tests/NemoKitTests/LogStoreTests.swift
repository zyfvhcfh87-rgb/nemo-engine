import XCTest

@testable import NemoKit

final class LogStoreTests: XCTestCase {
    func testParsesDiagLinesAndPlainText() {
        let j = LogEntry.parse(#"{"t":12,"ev":"warn","lvl":"warn","msg":"arena clamped","ctx":{"mb":20000}}"#, source: .server, id: 1)
        XCTAssertEqual(j.level, .warn)
        XCTAssertEqual(j.text, #"warn: arena clamped  {"ctx":{"mb":20000}}"#)
        let l = LogEntry.parse(#"{"t":1,"ev":"listening","lvl":"info","host":"127.0.0.1","port":6366}"#, source: .server, id: 2)
        XCTAssertEqual(l.level, .info)
        XCTAssertEqual(l.text, #"listening  {"host":"127.0.0.1","port":6366}"#)
        let e = LogEntry.parse("nemo serve: bind 127.0.0.1:6366: Address already in use", source: .stderr, id: 3)
        XCTAssertEqual(e.level, .warn)
        XCTAssertEqual(LogEntry.parse("fatal error: x", source: .stderr, id: 4).level, .error)
        // markdown / control text stays verbatim
        let md = LogEntry.parse("**bold** [link](http://x) `code`", source: .stdout, id: 5)
        XCTAssertEqual(md.text, "**bold** [link](http://x) `code`")
    }

    func testBufferDedupesAndBounds() {
        var b = LogBuffer(capacity: 3)
        for i in 0..<5 { b.append({ LogEntry(id: $0, date: Date(), level: .info, source: .app, text: "l\(i)") }) }
        XCTAssertEqual(b.entries.map(\.text), ["l2", "l3", "l4"])
        XCTAssertTrue(b.append({ LogEntry(id: $0, date: Date(), level: .warn, source: .server, text: "x") }, dedupeKey: "k"))
        XCTAssertFalse(b.append({ LogEntry(id: $0, date: Date(), level: .warn, source: .server, text: "x") }, dedupeKey: "k"))
        XCTAssertEqual(b.filtered(minLevel: .warn).map(\.text), ["x"])
        XCTAssertEqual(b.filtered(minLevel: .debug, search: "L3").map(\.text), ["l3"])
        XCTAssertEqual(Set(b.entries.map(\.id)).count, b.entries.count)
        b.clear()
        XCTAssertTrue(b.entries.isEmpty)
    }

    func testRequestSummary() {
        let e = AdminEvent(type: "request_end", data: [
            "id": "req_9", "finish": "stop", "prompt_tokens": 20480, "cached_tokens": 20112, "generated": 412,
            "ttft_ms": 1234.5, "decode_tok_s": 74.1, "total_ms": 7000,
        ])
        let r = RequestSummary(event: e)
        XCTAssertEqual(r?.cachedTokens, 20112)
        XCTAssertEqual(r?.decodeTokS, 74.1)
        XCTAssertNil(r?.error)
        XCTAssertNil(RequestSummary(event: AdminEvent(type: "log", data: [:])))
    }
}
