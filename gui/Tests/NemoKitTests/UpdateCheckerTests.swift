import Foundation
import XCTest

@testable import NemoKit

/// A scripted transport: path suffix → response; records every request. No network.
final class FakeTransport: UpdateTransport, @unchecked Sendable {
    private let lock = NSLock()
    private var routes: [(String, HTTPResponse)]
    private var log: [(URL, [String: String])] = []
    var failWith: UpdateCheckError?

    init(_ routes: [(String, HTTPResponse)] = []) { self.routes = routes }

    var calls: [URL] { lock.withLock { log.map(\.0) } }
    var lastHeaders: [String: String] { lock.withLock { log.last?.1 ?? [:] } }

    func get(_ url: URL, headers: [String: String], timeout: TimeInterval) async throws -> HTTPResponse {
        lock.withLock { log.append((url, headers)) }
        if let e = failWith { throw e }
        let path = url.path
        if let r = lock.withLock({ routes.first(where: { path.hasSuffix($0.0) })?.1 }) { return r }
        return HTTPResponse(status: 404, body: Data(#"{"message":"Not Found"}"#.utf8))
    }
}

func json(_ s: String, status: Int = 200) -> HTTPResponse { HTTPResponse(status: status, body: Data(s.utf8)) }

let newSha = "9f3c2b1a0e9d8c7b6a5f4e3d2c1b0a9f8e7d6c5b"
let oldSha = "f4b68ab0123456789abcdef0123456789abcdef0"

func commitsMain(_ sha: String = newSha, message: String = "Fix the thing\n\nLong body") -> String {
    #"{"sha":"\#(sha)","html_url":"https://github.com/zyfvhcfh87-rgb/nemo-engine/commit/\#(sha)","commit":{"message":"\#(message.replacingOccurrences(of: "\n", with: "\\n"))","committer":{"date":"2026-12-19T10:00:00Z"}}}"#
}

func compare(_ status: String, ahead: Int, behind: Int, titles: [String] = []) -> String {
    let commits = titles.map { #"{"commit":{"message":"\#($0)\nbody"}}"# }.joined(separator: ",")
        .replacingOccurrences(of: "\n", with: "\\n")
    return #"{"status":"\#(status)","ahead_by":\#(ahead),"behind_by":\#(behind),"commits":[\#(commits)]}"#
}

final class UpdateCheckerTests: XCTestCase {
    let build = BuildInfo(version: "0.1.0", commit: "f4b68ab", sourceRoot: "/Users/x/nemo-engine")

    // MARK: identity, versions, hosts

    func testBuildInfoFromInfoPlist() {
        let b = BuildInfo(infoDictionary: ["CFBundleShortVersionString": "0.1.0", "NemoBuildCommit": "F4B68AB-dirty",
                                           "NemoSourceRoot": "/Users/x/nemo-engine"])
        XCTAssertEqual(b.version, "0.1.0")
        XCTAssertTrue(b.isDirty)
        XCTAssertEqual(b.commitHash, "f4b68ab")
        XCTAssertEqual(b.shortCommit, "f4b68ab")
        XCTAssertTrue(b.isSourceBuild)
        XCTAssertEqual(b.semver, SemVer("0.1.0"))
        XCTAssertEqual(b.displayVersion, "0.1.0 (F4B68AB-dirty)")
        XCTAssertTrue(b.isDevBuild(channel: .releases), "dirty → dev badge on any channel")
        // placeholders of an unprocessed plist and absent keys = unknown
        let raw = BuildInfo(infoDictionary: ["CFBundleShortVersionString": "__VERSION__", "NemoBuildCommit": "__COMMIT__"])
        XCTAssertEqual(raw.version, "")
        XCTAssertFalse(raw.hasCommit)
        XCTAssertFalse(raw.isSourceBuild)
        XCTAssertEqual(raw.displayVersion, "dev (source)")
        XCTAssertFalse(BuildInfo(version: "0.1.0", commit: "unknown").hasCommit)
        let clean = BuildInfo(version: "0.1.0", commit: "f4b68ab")
        XCTAssertFalse(clean.isDevBuild(channel: .releases))
        XCTAssertTrue(clean.isDevBuild(channel: .main), "channel main shows the dev-build badge")
        XCTAssertFalse(clean.isSourceBuild, "no NemoSourceRoot = not a source build (release-bundle mode)")
    }

    func testBuildScriptEmbedsTheKeysTheAppReads() throws {
        let plist = try Repo.text("gui/Resources/Info.plist")
        for k in [BuildInfo.versionKey, BuildInfo.commitKey, BuildInfo.sourceRootKey] {
            XCTAssertTrue(plist.contains("<key>\(k)</key>"), "Info.plist template lacks \(k)")
        }
        let script = try Repo.text("scripts/build_gui.sh")
        XCTAssertTrue(script.contains("NemoSourceRoot"), "build_gui.sh writes NemoSourceRoot")
    }

    func testSemVerOrdering() {
        let order = ["0.1.0-alpha", "0.1.0-alpha.1", "0.1.0-alpha.beta", "0.1.0-beta.2", "0.1.0-beta.11", "0.1.0", "0.1.1", "0.2.0", "1.0.0"]
        let vs = order.compactMap(SemVer.init)
        XCTAssertEqual(vs.count, order.count)
        for i in 1..<vs.count { XCTAssertLessThan(vs[i - 1], vs[i], "\(vs[i - 1]) < \(vs[i])") }
        XCTAssertEqual(SemVer("v0.2.0"), SemVer("0.2.0+build.5"))
        for bad in ["", "1.2", "1.2.3.4", "a.b.c", "1.2.-3", "1.2.3-", "１.2.3"] { XCTAssertNil(SemVer(bad), bad) }
    }

    func testCanonicalOrigin() {
        for ok in ["https://github.com/zyfvhcfh87-rgb/nemo-engine", "https://github.com/zyfvhcfh87-rgb/nemo-engine.git",
                   "https://github.com/zyfvhcfh87-rgb/nemo-engine/", "git@github.com:zyfvhcfh87-rgb/nemo-engine.git",
                   "ssh://git@github.com/zyfvhcfh87-rgb/nemo-engine.git", "https://github.com/ZYFVHCFH87-RGB/Nemo-Engine.git\n"] {
            XCTAssertTrue(CanonicalRepo.matchesOrigin(ok), ok)
        }
        for bad in ["https://github.com/someone/nemo-engine.git", "https://github.com/zyfvhcfh87-rgb/nemo-engine-fork",
                    "https://gitlab.com/zyfvhcfh87-rgb/nemo-engine", "/tmp/origin.git", "http://github.com/zyfvhcfh87-rgb/nemo-engine",
                    "https://github.com/zyfvhcfh87-rgb/nemo-engine/../other", ""] {
            XCTAssertFalse(CanonicalRepo.matchesOrigin(bad), bad)
        }
    }

    func testHostAllowlist() {
        let a = HostAllowlist()
        for ok in ["https://api.github.com/repos/zyfvhcfh87-rgb/nemo-engine/commits/main",
                   "https://objects.githubusercontent.com/github-production-release-asset/x.zip",
                   "https://github.com/zyfvhcfh87-rgb/nemo-engine/releases/download/v0.2.0/NemoEngine-0.2.0.zip",
                   "https://github.com/zyfvhcfh87-rgb/nemo-engine", "https://API.GITHUB.COM:443/x"] {
            XCTAssertTrue(a.allows(URL(string: ok)!), ok)
        }
        for bad in ["http://api.github.com/x", "https://api.github.com:8443/x", "https://github.com/other/repo",
                    "https://github.com/zyfvhcfh87-rgb/nemo-engine-evil/x", "https://evil.example.com/repos",
                    "https://api.github.com.evil.example.com/x", "https://user:pw@api.github.com/x",
                    "https://raw.githubusercontent.com/zyfvhcfh87-rgb/nemo-engine/main/install.sh", "http://127.0.0.1:6366/x",
                    "file:///etc/passwd"] {
            XCTAssertFalse(a.allows(URL(string: bad)!), bad)
        }
        // an injected test base: that origin + path prefix only
        let t = HostAllowlist(extraBases: [URL(string: "http://127.0.0.1:5000/fx")!])
        XCTAssertTrue(t.allows(URL(string: "http://127.0.0.1:5000/fx/repos/a")!))
        XCTAssertFalse(t.allows(URL(string: "http://127.0.0.1:5000/other")!))
        XCTAssertFalse(t.allows(URL(string: "http://127.0.0.1:5001/fx/repos/a")!))
        XCTAssertFalse(t.allows(URL(string: "http://localhost:5000/fx/repos/a")!))
        XCTAssertTrue(HostAllowlist.isLoopbackTestBase(URL(string: "http://127.0.0.1:5000")!))
        XCTAssertFalse(HostAllowlist.isLoopbackTestBase(URL(string: "https://example.com")!))
        XCTAssertFalse(HostAllowlist.isLoopbackTestBase(URL(string: "http://10.0.0.2:80")!))
    }

    // MARK: channel main

    func testMainNewerCommitIsAvailableWithBehindCount() async {
        let t = FakeTransport([
            ("/commits/main", json(commitsMain())),
            ("/compare/f4b68ab...\(newSha)", json(compare("ahead", ahead: 3, behind: 0, titles: ["one", "two", "three"]))),
        ])
        let r = await UpdateChecker(build: build, channel: .main, transport: t).check()
        guard case .available(let i) = r else { return XCTFail("\(r)") }
        XCTAssertEqual(i.kind, .commit)
        XCTAssertEqual(i.key, newSha)
        XCTAssertEqual(i.displayKey, "9f3c2b1")
        XCTAssertEqual(i.behindBy, 3)
        XCTAssertEqual(i.aheadBy, 0)
        XCTAssertEqual(i.commitTitles, ["three", "two", "one"], "newest first")
        XCTAssertEqual(i.headline, "Fix the thing")
        XCTAssertEqual(i.summary, "Update available — 3 commits behind")
        XCTAssertNotNil(i.date)
        XCTAssertEqual(t.calls.map(\.absoluteString), [
            "https://api.github.com/repos/zyfvhcfh87-rgb/nemo-engine/commits/main",
            "https://api.github.com/repos/zyfvhcfh87-rgb/nemo-engine/compare/f4b68ab...\(newSha)",
        ])
        XCTAssertEqual(t.lastHeaders["Accept"], "application/vnd.github+json")
        XCTAssertEqual(t.lastHeaders["User-Agent"], "NemoEngine/0.1.0")
        XCTAssertEqual(UpdateInfo(kind: .commit, key: newSha, behindBy: 1).summary, "Update available — 1 commit behind")
    }

    func testMainSameCommitIsUpToDate() async {
        let t = FakeTransport([("/commits/main", json(commitsMain(oldSha)))])
        let r = await UpdateChecker(build: build, channel: .main, transport: t).check()
        XCTAssertEqual(r, .upToDate(dev: true))
        XCTAssertEqual(t.calls.count, 1, "no compare call when the prefix matches")
        // case-insensitive prefix match
        let upper = BuildInfo(version: "0.1.0", commit: "F4B68AB")
        let v1 = await UpdateChecker(build: upper, channel: .main, transport: t).check()
        XCTAssertEqual(v1, .upToDate(dev: true))
    }

    func testMainBuildAheadOrDiverged() async {
        let ahead = FakeTransport([("/commits/main", json(commitsMain())), ("/compare/f4b68ab...\(newSha)", json(compare("behind", ahead: 0, behind: 2)))])
        let v2 = await UpdateChecker(build: build, channel: .main, transport: ahead).check()
        XCTAssertEqual(v2, .upToDate(dev: true),
                       "a build ahead of main is not nagged")
        let ident = FakeTransport([("/commits/main", json(commitsMain())), ("/compare/f4b68ab...\(newSha)", json(compare("identical", ahead: 0, behind: 0)))])
        let v3 = await UpdateChecker(build: build, channel: .main, transport: ident).check()
        XCTAssertEqual(v3, .upToDate(dev: true))
        let div = FakeTransport([("/commits/main", json(commitsMain())), ("/compare/f4b68ab...\(newSha)", json(compare("diverged", ahead: 2, behind: 1, titles: ["a", "b"])))])
        guard case .available(let i) = await UpdateChecker(build: build, channel: .main, transport: div).check() else { return XCTFail() }
        XCTAssertEqual(i.behindBy, 2)
        XCTAssertEqual(i.aheadBy, 1)
    }

    func testMainUnknownCommitStillReportsNewerMain() async {
        // a local, unpushed build commit: GitHub cannot compare (404) → available, count unknown
        let t = FakeTransport([("/commits/main", json(commitsMain()))])
        guard case .available(let i) = await UpdateChecker(build: build, channel: .main, transport: t).check() else { return XCTFail() }
        XCTAssertNil(i.behindBy)
        XCTAssertEqual(i.summary, "Update available — main is at 9f3c2b1")
    }

    func testDirtyBuild() async {
        let dirty = BuildInfo(version: "0.1.0", commit: "f4b68ab-dirty", sourceRoot: "/r")
        let same = FakeTransport([("/commits/main", json(commitsMain(oldSha)))])
        let r1 = await UpdateChecker(build: dirty, channel: .main, transport: same).check()
        XCTAssertEqual(r1, .upToDate(dev: true), "a dirty build of main's commit is up to date (with the dev badge)")
        XCTAssertEqual(UpdatePresentation.make(r1, trigger: .manual, skippedVersion: nil, build: dirty).message,
                       "NemoEngine is up to date (dev build f4b68ab-dirty, main).")
        let newer = FakeTransport([("/commits/main", json(commitsMain())), ("/compare/f4b68ab...\(newSha)", json(compare("ahead", ahead: 1, behind: 0)))])
        let r2 = await UpdateChecker(build: dirty, channel: .main, transport: newer).check()
        XCTAssertNotNil(r2.info, "remote newer → available")
        let p = UpdatePresentation.make(r2, trigger: .automatic, skippedVersion: nil, build: dirty)
        XCTAssertNotNil(p.badge)
        XCTAssertFalse(p.notify, "dirty builds get the badge but no notification")
    }

    func testBuildWithoutCommitCannotCompare() async {
        let t = FakeTransport([("/commits/main", json(commitsMain()))])
        let r = await UpdateChecker(build: BuildInfo(version: "0.1.0", commit: ""), channel: .main, transport: t).check()
        guard case .error(let m) = r else { return XCTFail("\(r)") }
        XCTAssertTrue(m.contains("no commit hash"))
        XCTAssertTrue(t.calls.isEmpty, "nothing fetched")
    }

    // MARK: channel releases

    func testReleasesLatest() async {
        let body = #"{"tag_name":"v0.2.0","name":"NemoEngine 0.2.0","body":"- faster\n- fixes","published_at":"2027-01-02T03:04:05Z","html_url":"https://github.com/zyfvhcfh87-rgb/nemo-engine/releases/tag/v0.2.0","assets":[{"name":"NemoEngine-0.2.0.zip.sha256","size":90},{"name":"NemoEngine-0.2.0.zip","size":52428800}]}"#
        let t = FakeTransport([("/releases/latest", json(body))])
        let r = await UpdateChecker(build: build, channel: .releases, transport: t).check()
        guard case .available(let i) = r else { return XCTFail("\(r)") }
        XCTAssertEqual(i.kind, .release)
        XCTAssertEqual(i.key, "v0.2.0")
        XCTAssertEqual(i.version, "0.2.0")
        XCTAssertEqual(i.headline, "NemoEngine 0.2.0")
        XCTAssertEqual(i.notes, "- faster\n- fixes")
        XCTAssertEqual(i.assetName, "NemoEngine-0.2.0.zip")
        XCTAssertEqual(i.assetSize, 52_428_800)
        XCTAssertEqual(i.summary, "Update available — version 0.2.0")
        XCTAssertEqual(t.calls.map(\.path), ["/repos/zyfvhcfh87-rgb/nemo-engine/releases/latest"])
        // same or older → up to date
        for tag in ["0.1.0", "v0.1.0", "0.0.9", "0.1.0-rc.1"] {
            let s = FakeTransport([("/releases/latest", json(#"{"tag_name":"\#(tag)","assets":[]}"#))])
            let v4 = await UpdateChecker(build: build, channel: .releases, transport: s).check()
            XCTAssertEqual(v4, .upToDate(dev: false), tag)
        }
        // no releases yet: 404 is informational, not an error
        let none = FakeTransport([])
        let n = await UpdateChecker(build: build, channel: .releases, transport: none).check()
        XCTAssertEqual(n, .noReleases)
        XCTAssertEqual(UpdatePresentation.make(n, trigger: .automatic, skippedVersion: nil, build: build), UpdatePresentation())
        XCTAssertTrue(UpdatePresentation.make(n, trigger: .manual, skippedVersion: nil, build: build).message?.contains("No releases") == true)
        // a tag that is not a version
        let bad = FakeTransport([("/releases/latest", json(#"{"tag_name":"nightly"}"#))])
        guard case .error = await UpdateChecker(build: build, channel: .releases, transport: bad).check() else { return XCTFail() }
    }

    func testHTTPErrorsAndBadJSONAreErrors() async {
        let limited = FakeTransport([("/commits/main", json(#"{"message":"API rate limit exceeded for 1.2.3.4."}"#, status: 403))])
        guard case .error(let m) = await UpdateChecker(build: build, channel: .main, transport: limited).check() else { return XCTFail() }
        XCTAssertTrue(m.contains("403") && m.contains("rate limit"), m)
        let garbage = FakeTransport([("/commits/main", json("<html>"))])
        guard case .error = await UpdateChecker(build: build, channel: .main, transport: garbage).check() else { return XCTFail() }
        let noSha = FakeTransport([("/commits/main", json(#"{"sha":"xyz"}"#))])
        guard case .error = await UpdateChecker(build: build, channel: .main, transport: noSha).check() else { return XCTFail() }
        let offline = FakeTransport([])
        offline.failWith = .network("offline")
        let v5 = await UpdateChecker(build: build, channel: .main, transport: offline).check()
        XCTAssertEqual(v5, .error("offline"))
    }

    // MARK: the real transport against a local HTTP fixture

    func testRealTransportSendsHeadersAndParses() async throws {
        let stub = try StubHTTPServer { r in
            if r.path.hasSuffix("/commits/main") { return (200, commitsMain()) }
            if r.path.contains("/compare/") { return (200, compare("ahead", ahead: 2, behind: 0, titles: ["x", "y"])) }
            return (404, "{}")
        }
        defer { stub.stop() }
        let base = URL(string: "http://127.0.0.1:\(stub.port)/fx")!
        let r = await UpdateChecker(build: build, channel: .main, baseURL: base).check()
        XCTAssertEqual(r.info?.behindBy, 2)
        XCTAssertEqual(stub.requests.map(\.path), ["/fx/repos/zyfvhcfh87-rgb/nemo-engine/commits/main",
                                                   "/fx/repos/zyfvhcfh87-rgb/nemo-engine/compare/f4b68ab...\(newSha)"])
        XCTAssertEqual(stub.requests.first?.headers["user-agent"], "NemoEngine/0.1.0")
        XCTAssertEqual(stub.requests.first?.headers["accept"], "application/vnd.github+json")
        XCTAssertNil(stub.requests.first?.headers["cookie"])
    }

    func testRedirectToAnotherHostIsBlocked() async throws {
        let stub = try StubHTTPServer(withHeaders: { _ in (302, ["Location": "https://evil.example.com/payload.json"], "") })
        defer { stub.stop() }
        let r = await UpdateChecker(build: build, channel: .main, baseURL: URL(string: "http://127.0.0.1:\(stub.port)")!).check()
        guard case .error(let m) = r else { return XCTFail("\(r)") }
        XCTAssertTrue(m.contains("blocked") && m.contains("evil.example.com"), m)
        XCTAssertEqual(stub.requests.count, 1)
        // silent when automatic, a calm line when manual
        XCTAssertEqual(UpdatePresentation.make(r, trigger: .automatic, skippedVersion: nil, build: build), UpdatePresentation())
    }

    func testRedirectInsideTheAllowedBaseIsFollowed() async throws {
        let stub = try StubHTTPServer(withHeaders: { r in
            if r.path.hasSuffix("/old/commits/main") { return (301, ["Location": "/repos/zyfvhcfh87-rgb/nemo-engine/commits/main?moved=1"], "") }
            if r.path.hasSuffix("/commits/main?moved=1") { return (200, [:], commitsMain(oldSha)) }
            return (404, [:], "{}")
        })
        defer { stub.stop() }
        let t = URLSessionUpdateTransport(allowlist: HostAllowlist(extraBases: [URL(string: "http://127.0.0.1:\(stub.port)")!]))
        let resp = try await t.get(URL(string: "http://127.0.0.1:\(stub.port)/repos/zyfvhcfh87-rgb/nemo-engine/old/commits/main")!,
                                   headers: [:], timeout: 5)
        XCTAssertEqual(resp.status, 200)
        XCTAssertEqual(stub.requests.count, 2)
    }

    func testDisallowedHostIsNeverContacted() async throws {
        let stub = try StubHTTPServer { _ in (200, commitsMain()) }
        defer { stub.stop() }
        let t = URLSessionUpdateTransport(allowlist: HostAllowlist())   // the injected base is NOT added
        do {
            _ = try await t.get(URL(string: "http://127.0.0.1:\(stub.port)/repos/x")!, headers: [:], timeout: 2)
            XCTFail("must refuse")
        } catch let e as UpdateCheckError {
            XCTAssertEqual(e, .hostNotAllowed("127.0.0.1"))
        }
        XCTAssertEqual(stub.requests.count, 0)
    }

    func testOfflineAndTimeoutFailFastAndSilently() async throws {
        // a port nobody listens on
        let s = try StubHTTPServer { _ in (200, "{}") }
        let dead = s.port
        s.stop()
        try await Task.sleep(nanoseconds: 150_000_000)
        let t0 = Date()
        let r = await UpdateChecker(build: build, channel: .main, baseURL: URL(string: "http://127.0.0.1:\(dead)")!, timeout: 3).check()
        XCTAssertTrue(r.isError, "\(r)")
        XCTAssertLessThan(Date().timeIntervalSince(t0), 3.5)
        XCTAssertEqual(UpdatePresentation.make(r, trigger: .automatic, skippedVersion: nil, build: build), UpdatePresentation(),
                       "automatic: no badge, no notification, no message")
        XCTAssertTrue(UpdatePresentation.make(r, trigger: .manual, skippedVersion: nil, build: build).message?.hasPrefix("Could not check for updates") == true)
        // a server that hangs: the short timeout ends it
        let slow = try StubHTTPServer { _ in
            Thread.sleep(forTimeInterval: 2.5)
            return (200, commitsMain())
        }
        defer { slow.stop() }
        let t1 = Date()
        let r2 = await UpdateChecker(build: build, channel: .main, baseURL: URL(string: "http://127.0.0.1:\(slow.port)")!, timeout: 0.5).check()
        guard case .error(let m) = r2 else { return XCTFail("\(r2)") }
        XCTAssertTrue(m.contains("timed out"), m)
        XCTAssertLessThan(Date().timeIntervalSince(t1), 2.4)
        XCTAssertEqual(UpdateChecker(build: build, channel: .main, timeout: 60).timeout, 10, "timeouts are capped at 10 s")
    }

    // MARK: presentation, skip, schedule, relaunch

    func testSkipLogic() {
        let info = UpdateInfo(kind: .commit, key: newSha, behindBy: 2)
        let r = UpdateCheckResult.available(info)
        let shown = UpdatePresentation.make(r, trigger: .automatic, skippedVersion: nil, build: build)
        XCTAssertEqual(shown.badge, "Update available — 2 commits behind")
        XCTAssertTrue(shown.notify)
        XCTAssertFalse(shown.skipped)
        for skip in [newSha, String(newSha.prefix(7)), newSha.uppercased()] {
            let p = UpdatePresentation.make(r, trigger: .automatic, skippedVersion: skip, build: build)
            XCTAssertNil(p.badge, skip)
            XCTAssertFalse(p.notify, skip)
            XCTAssertTrue(p.skipped, skip)
            let m = UpdatePresentation.make(r, trigger: .manual, skippedVersion: skip, build: build)
            XCTAssertTrue(m.skipped && m.message?.contains("skipped") == true, "Check for Updates… still shows a skipped update")
        }
        XCTAssertFalse(UpdatePresentation.isSkipped(info, skippedVersion: "9f3c2"), "too short a prefix")
        XCTAssertFalse(UpdatePresentation.isSkipped(info, skippedVersion: oldSha), "an older skip does not hide a newer commit")
        XCTAssertFalse(UpdatePresentation.isSkipped(info, skippedVersion: ""))
        let rel = UpdateInfo(kind: .release, key: "v0.2.0", version: "0.2.0")
        XCTAssertTrue(UpdatePresentation.isSkipped(rel, skippedVersion: "0.2.0"))
        XCTAssertTrue(UpdatePresentation.isSkipped(rel, skippedVersion: "v0.2.0"))
        XCTAssertFalse(UpdatePresentation.isSkipped(rel, skippedVersion: "v0.1.9"))
        // one notification per update key
        XCTAssertFalse(UpdatePresentation.make(r, trigger: .automatic, skippedVersion: nil, build: build, alreadyNotifiedKey: newSha).notify)
        XCTAssertFalse(UpdatePresentation.make(r, trigger: .manual, skippedVersion: nil, build: build).notify, "manual checks do not notify")
        XCTAssertEqual(UpdatePresentation.make(.upToDate(dev: true), trigger: .automatic, skippedVersion: nil, build: build), UpdatePresentation())
    }

    func testScheduler() {
        let suite = "nemokit-updates-\(UUID().uuidString)"
        let ud = UserDefaults(suiteName: suite)!
        defer { ud.removePersistentDomain(forName: suite) }
        let store = UpdateDefaults(ud)
        final class Clock: @unchecked Sendable { var t = Date(timeIntervalSince1970: 1_800_000_000) }
        let clock = Clock()
        var s = UpdateScheduler(mode: .off, store: store, now: { clock.t })
        XCTAssertFalse(s.dueAtLaunch())
        XCTAssertFalse(s.dueOnTick())
        XCTAssertNil(s.secondsUntilDue())
        s.mode = .launch
        XCTAssertTrue(s.dueAtLaunch(), "launch: once after startup")
        XCTAssertFalse(s.dueOnTick(), "launch: never on the timer")
        s.mode = .daily
        XCTAssertTrue(s.dueAtLaunch(), "never checked")
        XCTAssertEqual(s.secondsUntilDue(), 0)
        s.record(.error("offline"))
        XCTAssertNil(store.lastCheckAt, "errors are not recorded (an offline launch retries later)")
        s.record(.upToDate(dev: true))
        XCTAssertEqual(store.lastCheckAt, clock.t)
        XCTAssertFalse(s.dueAtLaunch())
        clock.t += 23 * 3600
        XCTAssertFalse(s.dueOnTick())
        XCTAssertEqual(s.secondsUntilDue(), 3600)
        clock.t += 3600
        XCTAssertTrue(s.dueOnTick(), "24 h later")
        XCTAssertTrue(s.dueAtLaunch())
        s.record(.available(UpdateInfo(kind: .commit, key: newSha)))
        XCTAssertFalse(s.dueOnTick())
        clock.t -= 2 * 3600   // the clock went back
        XCTAssertTrue(s.dueOnTick())
        // persisted across instances (UserDefaults)
        XCTAssertNotNil(UpdateDefaults(ud).lastCheckAt)
        store.notifiedKey = newSha
        XCTAssertEqual(UpdateDefaults(ud).notifiedKey, newSha)
    }

    func testRelaunchMarker() {
        XCTAssertEqual(RelaunchMarker.intent(phase: .ready, processAlive: true), .eager)
        XCTAssertEqual(RelaunchMarker.intent(phase: .busy(BusyInfo(phase: "generating")), processAlive: true), .eager)
        XCTAssertEqual(RelaunchMarker.intent(phase: .loading(phase: nil), processAlive: true), .eager)
        XCTAssertEqual(RelaunchMarker.intent(phase: .unloaded(reason: "idle"), processAlive: true), .lazy, "idle-unloaded → lazy")
        XCTAssertEqual(RelaunchMarker.intent(phase: .unloaded(reason: "manual"), processAlive: true), .lazy)
        XCTAssertEqual(RelaunchMarker.intent(phase: .stopped, processAlive: false), .none)
        XCTAssertEqual(RelaunchMarker.intent(phase: .ready, processAlive: false), .none)
        let suite = "nemokit-relaunch-\(UUID().uuidString)"
        let ud = UserDefaults(suiteName: suite)!
        defer { ud.removePersistentDomain(forName: suite) }
        let store = UpdateDefaults(ud)
        let t = Date(timeIntervalSince1970: 1_800_000_000)
        XCTAssertNil(store.consumeRelaunchMarker(now: t))
        store.setRelaunchMarker(RelaunchMarker(start: .eager, fromCommit: "f4b68ab", at: t))
        XCTAssertEqual(UpdateDefaults(ud).peekRelaunchMarker()?.start, .eager, "another instance sees it")
        XCTAssertEqual(store.consumeRelaunchMarker(now: t.addingTimeInterval(30)), RelaunchMarker(start: .eager, fromCommit: "f4b68ab", at: t))
        XCTAssertNil(store.consumeRelaunchMarker(now: t.addingTimeInterval(31)), "read once")
        store.setRelaunchMarker(RelaunchMarker(start: .lazy, fromCommit: "x", at: t))
        XCTAssertNil(store.consumeRelaunchMarker(now: t.addingTimeInterval(3600)), "a stale marker is dropped")
        XCTAssertNil(store.peekRelaunchMarker(), "and cleared")
        XCTAssertEqual(RelaunchArgs.parentPid(["/x/NemoEngine", "--nemo-relaunch-after", "4242"]), 4242)
        XCTAssertNil(RelaunchArgs.parentPid(["/x/NemoEngine", "--nemo-relaunch-after"]))
        XCTAssertNil(RelaunchArgs.parentPid(["/x/NemoEngine", "--nemo-relaunch-after", "1"]))
        XCTAssertTrue(RelaunchArgs.waitForExit(pid: 999_999, timeout: 0.5), "a pid that does not exist has exited")
        XCTAssertFalse(RelaunchArgs.waitForExit(pid: getpid(), timeout: 0.3))
    }

    func testDiagnosticMode() async throws {
        let stub = try StubHTTPServer { r in
            if r.path.hasSuffix("/commits/main") { return (200, commitsMain()) }
            if r.path.contains("/compare/") { return (200, compare("ahead", ahead: 4, behind: 0, titles: ["t1"])) }
            return (404, #"{"message":"Not Found"}"#)
        }
        defer { stub.stop() }
        let base = "http://127.0.0.1:\(stub.port)"
        let (out, code) = await UpdateDiagnostic.run(arguments: ["NemoEngine", "--update-check-json", "--update-base-url", base], build: build)
        XCTAssertEqual(code, 0)
        let j = try JSONValue.parse(out)
        XCTAssertEqual(j["result"], "available")
        XCTAssertEqual(j["key"]?.stringValue, newSha)
        XCTAssertEqual(j["behind"], 4)
        XCTAssertEqual(j["auto"]?["notify"], true)
        XCTAssertEqual(j["build"]?["commit"], "f4b68ab")
        let (rel, _) = await UpdateDiagnostic.run(arguments: ["--update-check-json", "--update-base-url", base, "--update-channel", "releases"], build: build)
        XCTAssertEqual(try JSONValue.parse(rel)["result"], "no_releases")
        let (same, _) = await UpdateDiagnostic.run(arguments: ["--update-check-json", "--update-base-url", base, "--build-commit", "9f3c2b1"], build: build)
        XCTAssertEqual(try JSONValue.parse(same)["result"], "up_to_date")
        let (_, bad) = await UpdateDiagnostic.run(arguments: ["--update-check-json", "--update-base-url", "https://example.com"], build: build)
        XCTAssertEqual(bad, 2, "the override is loopback only")
        XCTAssertTrue(UpdateDiagnostic.requested(["x", "--update-check-json"]))
        XCTAssertFalse(UpdateDiagnostic.requested(["x"]))
    }

    func testUserAgentWithoutVersion() {
        XCTAssertEqual(UpdateChecker(build: BuildInfo(version: "", commit: "abc1234"), channel: .main, transport: FakeTransport()).headers["User-Agent"],
                       "NemoEngine/dev")
    }
}
