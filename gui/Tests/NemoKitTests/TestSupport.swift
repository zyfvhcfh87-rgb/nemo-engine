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
