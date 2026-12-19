import Darwin
import Foundation
import XCTest

@testable import NemoKit

/// Environment for git in tests: no user/system config (no signing, hooks or credential helpers from this
/// Mac), a fixed identity, no prompts. Never any network: origin is a local bare repository.
func testGitEnvironment(home: String, extra: [String: String] = [:]) -> [String: String] {
    var e: [String: String] = [
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": home, "LC_ALL": "C",
        "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1", "GIT_TERMINAL_PROMPT": "0",
        "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid",
    ]
    for (k, v) in extra { e[k] = v }
    return e
}

/// A fake scripts/build_gui.sh: no engine, no Swift. Env knobs: NEMO_FAKE_BUILD_FAIL, NEMO_FAKE_BUILD_SLEEP,
/// NEMO_FAKE_BUILD_PIDFILE.
let fakeBuildScript = """
#!/usr/bin/env bash
# fake scripts/build_gui.sh (NemoKitTests): prints the real script's step markers, writes a stub bundle
set -euo pipefail
echo "== engine: make -f tests/diag.mk nemo (fake)"
if [ -n "${NEMO_FAKE_BUILD_PIDFILE:-}" ]; then echo "$$" > "$NEMO_FAKE_BUILD_PIDFILE"; fi
if [ -n "${NEMO_FAKE_BUILD_SLEEP:-}" ]; then sleep "$NEMO_FAKE_BUILD_SLEEP"; fi
echo "== gui: swift build -c release --package-path gui (fake)"
if [ -n "${NEMO_FAKE_BUILD_FAIL:-}" ]; then echo "gui/Sources/X.swift:1:1: error: synthetic build failure" >&2; exit 3; fi
APP="$PWD/build/NemoEngine.app"
echo "== assemble $APP"
mkdir -p "$APP/Contents/MacOS"
printf '#!/bin/sh\\nexit 0\\n' > "$APP/Contents/MacOS/NemoEngine"
chmod +x "$APP/Contents/MacOS/NemoEngine"
echo "built $APP"

"""

/// origin.git (bare) ← seed (publishes upstream commits) ; work = the checkout the app was "built from".
final class GitFixture {
    let dir: URL
    let origin: String
    let seed: String
    let work: String
    let env: [String: String]
    let runner = PosixCommandRunner()

    init(_ name: String = #function) async throws {
        dir = try tempDir(name)
        origin = dir.appendingPathComponent("origin.git").path
        seed = dir.appendingPathComponent("seed").path
        work = dir.appendingPathComponent("work").path
        env = testGitEnvironment(home: dir.path)
        try await git(["init", "--quiet", "--bare", "-b", "main", origin])
        try await git(["clone", "--quiet", origin, seed])
        try await git(["-C", seed, "symbolic-ref", "HEAD", "refs/heads/main"])
        try FileManager.default.createDirectory(atPath: seed + "/scripts", withIntermediateDirectories: true)
        try fakeBuildScript.write(toFile: seed + "/scripts/build_gui.sh", atomically: true, encoding: .utf8)
        try "build/\n".write(toFile: seed + "/.gitignore", atomically: true, encoding: .utf8)
        try "0.1.0\n".write(toFile: seed + "/VERSION", atomically: true, encoding: .utf8)
        try await git(["-C", seed, "add", "-A"])
        try await git(["-C", seed, "commit", "--quiet", "-m", "initial"])
        try await git(["-C", seed, "push", "--quiet", "origin", "main"])
        try await git(["clone", "--quiet", origin, work])
    }

    deinit { try? FileManager.default.removeItem(at: dir) }

    @discardableResult
    func git(_ args: [String]) async throws -> String {
        let r = await runner.run(["/usr/bin/git"] + args, cwd: nil, environment: env, timeout: 30, onLine: nil)
        guard r.ok else { throw NSError(domain: "git", code: Int(r.status), userInfo: [NSLocalizedDescriptionKey: "git \(args): \(r.output)"]) }
        return r.trimmed
    }

    /// A new upstream commit (pushed to origin) — the work checkout falls behind.
    func publish(_ file: String, _ text: String, _ msg: String) async throws {
        try text.write(toFile: seed + "/" + file, atomically: true, encoding: .utf8)
        try await git(["-C", seed, "add", "-A"])
        try await git(["-C", seed, "commit", "--quiet", "-m", msg])
        try await git(["-C", seed, "push", "--quiet", "origin", "main"])
    }

    func commitLocally(_ file: String, _ text: String, _ msg: String) async throws {
        try text.write(toFile: work + "/" + file, atomically: true, encoding: .utf8)
        try await git(["-C", work, "add", "-A"])
        try await git(["-C", work, "commit", "--quiet", "-m", msg])
    }

    func head(_ repo: String) async throws -> String { try await git(["-C", repo, "rev-parse", "HEAD"]) }

    /// The running app's identity: built from `work` at its current HEAD.
    func build(commit: String? = nil) async throws -> BuildInfo {
        var c = commit ?? ""
        if commit == nil { c = try await git(["-C", work, "rev-parse", "--short", "HEAD"]) }
        return BuildInfo(version: "0.1.0", commit: c, sourceRoot: work)
    }

    func options(extraEnv: [String: String] = [:], canonical: Bool = false) -> SourceUpdaterOptions {
        var o = SourceUpdaterOptions()
        let originPath = origin
        if !canonical { o.originMatches = { $0 == originPath } }
        o.environment = testGitEnvironment(home: dir.path, extra: extraEnv)
        o.buildTimeout = 60
        return o
    }
}

/// Records the app-side hooks in call order.
final class HookRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private(set) var calls: [String] = []
    private(set) var relaunched: (URL, RelaunchMarker)?
    var intent: RelaunchMarker.ServerStart = .eager
    var relaunchError: Error?

    private func note(_ s: String) { lock.withLock { calls.append(s) } }
    var log: [String] { lock.withLock { calls } }

    var hooks: InstallHooks {
        InstallHooks(
            captureServerIntent: { [self] in
                note("capture")
                return intent
            },
            stopServer: { [self] in note("stop") },
            restoreServer: { [self] i in note("restore:\(i.rawValue)") },
            relaunch: { [self] url, m in
                note("relaunch")
                if let e = relaunchError { throw e }
                lock.withLock { relaunched = (url, m) }
            })
    }
}

final class EventLog: @unchecked Sendable {
    private let lock = NSLock()
    private var ev: [InstallEvent] = []
    func add(_ e: InstallEvent) { lock.withLock { ev.append(e) } }
    var events: [InstallEvent] { lock.withLock { ev } }
    var stages: [InstallStage] { events.compactMap { if case .stage(let s) = $0 { return s } else { return nil } } }
    var lines: [String] { events.compactMap { if case .line(let l) = $0 { return l } else { return nil } } }
}

/// A scripted runner for paths a real repository cannot produce on demand (a pull that fails after the
/// checks passed).
final class FakeRunner: CommandRunner, @unchecked Sendable {
    struct Rule {
        let match: @Sendable ([String]) -> Bool
        let result: CommandResult
    }

    private let lock = NSLock()
    var rules: [Rule] = []
    private(set) var calls: [[String]] = []

    func on(_ match: @escaping @Sendable ([String]) -> Bool, _ status: Int32 = 0, _ out: String = "") {
        rules.append(Rule(match: match, result: CommandResult(status: status, output: out)))
    }

    var log: [[String]] { lock.withLock { calls } }

    func run(_ argv: [String], cwd: String?, environment: [String: String], timeout: TimeInterval,
             onLine: (@Sendable (String) -> Void)?) async -> CommandResult {
        lock.withLock { calls.append(argv) }
        guard let r = rules.first(where: { $0.match(argv) })?.result else {
            return CommandResult(status: 1, output: "unexpected command \(argv)")
        }
        r.lines.forEach { onLine?($0) }
        return r
    }
}

final class SourceUpdaterTests: XCTestCase {
    // MARK: runner + build log

    func testPosixRunner() async throws {
        let r = PosixCommandRunner()
        let env = ["PATH": "/usr/bin:/bin"]
        let a = await r.run(["/bin/sh", "-c", "echo out; echo err >&2; exit 7"], cwd: nil, environment: env, timeout: 10, onLine: nil)
        XCTAssertEqual(a.status, 7)
        XCTAssertFalse(a.ok)
        XCTAssertEqual(Set(a.lines), ["out", "err"], "stdout + stderr combined")
        let dir = try tempDir()
        let b = await r.run(["/bin/pwd"], cwd: dir.path, environment: env, timeout: 10, onLine: nil)
        XCTAssertTrue(b.ok)
        XCTAssertEqual(URL(fileURLWithPath: b.trimmed).resolvingSymlinksInPath(), dir.resolvingSymlinksInPath())
        let lines = EventLog()
        let c = await r.run(["/bin/sh", "-c", "for i in 1 2 3; do echo line$i; done; printf tail"], cwd: nil, environment: env, timeout: 10,
                            onLine: { lines.add(.line($0)) })
        XCTAssertTrue(c.ok)
        XCTAssertEqual(lines.lines, ["line1", "line2", "line3", "tail"])
        let missing = await r.run(["/nonexistent/tool"], cwd: nil, environment: env, timeout: 10, onLine: nil)
        XCTAssertEqual(missing.status, 127)
        // the timeout kills the whole group (the shell's sleep child too)
        let t0 = Date()
        let d = await r.run(["/bin/sh", "-c", "sleep 30; echo never"], cwd: nil, environment: env, timeout: 0.5, onLine: nil)
        XCTAssertTrue(d.timedOut)
        XCTAssertFalse(d.ok)
        XCTAssertLessThan(Date().timeIntervalSince(t0), 6)
        XCTAssertFalse(d.output.contains("never"))
        // env is exactly what was passed (no inheritance)
        let e = await r.run(["/usr/bin/env"], cwd: nil, environment: ["ONLY": "1"], timeout: 10, onLine: nil)
        XCTAssertEqual(e.trimmed, "ONLY=1")
    }

    func testRunnerCancellationKillsTheGroup() async throws {
        let dir = try tempDir()
        let pidFile = dir.appendingPathComponent("child.pid").path
        let r = PosixCommandRunner()
        let task = Task {
            await r.run(["/bin/sh", "-c", "sleep 30 & echo $! > '\(pidFile)'; wait"], cwd: nil, environment: ["PATH": "/usr/bin:/bin"],
                        timeout: 60, onLine: nil)
        }
        for _ in 0..<100 where !FileManager.default.fileExists(atPath: pidFile) { try await Task.sleep(nanoseconds: 50_000_000) }
        try await Task.sleep(nanoseconds: 100_000_000)
        let child = Int32(try String(contentsOfFile: pidFile, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines)) ?? 0
        XCTAssertGreaterThan(child, 1)
        let t0 = Date()
        task.cancel()
        let res = await task.value
        XCTAssertTrue(res.cancelled)
        XCTAssertLessThan(Date().timeIntervalSince(t0), 6)
        var gone = false
        for _ in 0..<40 {
            if kill(child, 0) != 0 { gone = true; break }
            try await Task.sleep(nanoseconds: 100_000_000)
        }
        XCTAssertTrue(gone, "the grandchild (sleep) was killed with the group")
    }

    func testBuildLogParsing() {
        XCTAssertEqual(BuildLog.classify("== engine: make -f tests/diag.mk nemo"), .step("engine: make -f tests/diag.mk nemo"))
        XCTAssertEqual(BuildLog.classify("built /Users/x/nemo-engine/build/NemoEngine.app"), .built("/Users/x/nemo-engine/build/NemoEngine.app"))
        XCTAssertEqual(BuildLog.classify("/x/App.swift:12:5: error: cannot find 'foo' in scope"), .error)
        XCTAssertEqual(BuildLog.classify("make: *** [build/nemo] Error 1"), .error)
        XCTAssertEqual(BuildLog.classify("error: fatalError"), .error)
        XCTAssertEqual(BuildLog.classify("/x/a.cpp:3:1: warning: unused variable"), .warning)
        XCTAssertEqual(BuildLog.classify("Compiling NemoKit Updates.swift"), .plain)
        XCTAssertEqual(BuildLog.classify("Build complete! (5.98 sec)"), .plain)
        var log = BuildLog(capacity: 10)
        for i in 0..<25 { log.append("line \(i)") }
        log.append("== assemble /x/build/NemoEngine.app (0.1.0, abc1234)")
        log.append("x.swift:1:1: error: boom")
        log.append("built /x/build/NemoEngine.app")
        XCTAssertEqual(log.lines.count, 10)
        XCTAssertEqual(log.dropped, 18)
        XCTAssertEqual(log.step, "assemble /x/build/NemoEngine.app (0.1.0, abc1234)")
        XCTAssertEqual(log.errors, ["x.swift:1:1: error: boom"])
        XCTAssertEqual(log.builtApp, "/x/build/NemoEngine.app")
        XCTAssertEqual(log.tail(2), ["x.swift:1:1: error: boom", "built /x/build/NemoEngine.app"])
        // the real script's markers are the ones the sheet shows
        let real = (try? Repo.text("scripts/build_gui.sh")) ?? ""
        XCTAssertTrue(real.contains("step \"engine:") && real.contains("echo \"built $APP\""), "build_gui.sh markers changed")
    }

    // MARK: eligibility (real git on temporary repositories)

    func testNotASourceBuildIsUnavailable() async {
        let fake = FakeRunner()
        let u = SourceUpdater(build: BuildInfo(version: "0.1.0", commit: "abc1234"), runner: fake)
        guard case .unavailable(let m) = await u.eligibility() else { return XCTFail() }
        XCTAssertTrue(m.contains("cannot update itself") && m.contains("source checkout"), m)
        XCTAssertTrue(fake.log.isEmpty, "release-bundle mode runs nothing")
        let gone = SourceUpdater(build: BuildInfo(version: "0.1.0", commit: "abc1234", sourceRoot: "/nonexistent/nemo-engine"), runner: fake)
        guard case .unavailable(let g) = await gone.eligibility() else { return XCTFail() }
        XCTAssertTrue(g.contains("is gone"), g)
        // and install refuses without touching the server
        let rec = HookRecorder()
        let out = await u.install(.update, hooks: rec.hooks, progress: { _ in })
        guard case .refused = out else { return XCTFail("\(out)") }
        XCTAssertEqual(rec.log, [])
    }

    func testNotAGitCheckoutOrNotItsTop() async throws {
        let f = try await GitFixture()
        let plain = try tempDir()
        let u = SourceUpdater(build: BuildInfo(version: "0.1.0", commit: "abc1234", sourceRoot: plain.path), options: f.options())
        guard case .unavailable(let m) = await u.eligibility(fetch: false) else { return XCTFail() }
        XCTAssertTrue(m.contains("not a git checkout"), m)
        let sub = SourceUpdater(build: BuildInfo(version: "0.1.0", commit: "abc1234", sourceRoot: f.work + "/scripts"), options: f.options())
        guard case .unavailable(let s) = await sub.eligibility(fetch: false) else { return XCTFail() }
        XCTAssertTrue(s.contains("not the top"), s)
    }

    func testUpToDateAndRebuildState() async throws {
        let f = try await GitFixture()
        let u = SourceUpdater(build: try await f.build(), options: f.options())
        let e = await u.eligibility()
        let head = try await f.head(f.work)
        XCTAssertEqual(e, .upToDate(head: head, needsRebuild: false))
        // the app was built from an older commit: the checkout is at origin/main but unbuilt
        let older = SourceUpdater(build: BuildInfo(version: "0.1.0", commit: "0000000", sourceRoot: f.work), options: f.options())
        let v1 = await older.eligibility()
        XCTAssertEqual(v1, .upToDate(head: head, needsRebuild: true))
        // a dirty build of HEAD is not "needs rebuild"
        let dirty = SourceUpdater(build: BuildInfo(version: "0.1.0", commit: String(head.prefix(7)) + "-dirty", sourceRoot: f.work), options: f.options())
        let v2 = await dirty.eligibility()
        XCTAssertEqual(v2, .upToDate(head: head, needsRebuild: false))
    }

    func testBehind() async throws {
        let f = try await GitFixture()
        let u = SourceUpdater(build: try await f.build(), options: f.options())
        try await f.publish("a.txt", "a", "feat: first upstream change")
        try await f.publish("b.txt", "b", "fix: second upstream change")
        guard case .behind(let p) = await u.eligibility() else { return XCTFail() }
        XCTAssertEqual(p.behind, 2)
        let v3 = try await f.head(f.work)
        XCTAssertEqual(p.head, v3)
        let v4 = try await f.head(f.seed)
        XCTAssertEqual(p.remote, v4)
        XCTAssertEqual(p.titles.map { String($0.split(separator: " ", maxSplits: 1)[1]) },
                       ["fix: second upstream change", "feat: first upstream change"])
        let v5 = await u.eligibility().message
        XCTAssertEqual(v5, "2 new commits on origin/main (\(p.head.prefix(7)) → \(p.remote.prefix(7))).")
        // without fetch the new commits are invisible (origin/main is the clone's)
        let f2 = try await GitFixture("testBehindNoFetch")
        let u2 = SourceUpdater(build: try await f2.build(), options: f2.options())
        try await f2.publish("c.txt", "c", "c")
        guard case .upToDate = await u2.eligibility(fetch: false) else { return XCTFail() }
    }

    func testDirtyTreeIsRefused() async throws {
        let f = try await GitFixture()
        try await f.publish("a.txt", "a", "upstream")
        let u = SourceUpdater(build: try await f.build(), options: f.options())
        try "scratch".write(toFile: f.work + "/notes.txt", atomically: true, encoding: .utf8)
        let v6 = await u.eligibility()
        XCTAssertEqual(v6, .refused("uncommitted changes in \(f.work); commit or stash first"))
        try FileManager.default.removeItem(atPath: f.work + "/notes.txt")
        try "0.9.9\n".write(toFile: f.work + "/VERSION", atomically: true, encoding: .utf8)   // a modified tracked file
        let v7 = await u.eligibility()
        XCTAssertEqual(v7, .refused("uncommitted changes in \(f.work); commit or stash first"))
        // build output (ignored) does not count
        try await f.git(["-C", f.work, "checkout", "--", "VERSION"])
        try FileManager.default.createDirectory(atPath: f.work + "/build/NemoEngine.app", withIntermediateDirectories: true)
        guard case .behind = await u.eligibility() else { return XCTFail() }
        // install on a dirty tree: refused before the server is touched, nothing pulled
        try "scratch".write(toFile: f.work + "/notes.txt", atomically: true, encoding: .utf8)
        let before = try await f.head(f.work)
        let rec = HookRecorder()
        let out = await u.install(.update, hooks: rec.hooks, progress: { _ in })
        XCTAssertEqual(out, .refused("uncommitted changes in \(f.work); commit or stash first"))
        XCTAssertEqual(rec.log, [], "the server is not stopped")
        let v8 = try await f.head(f.work)
        XCTAssertEqual(v8, before)
    }

    func testWrongOriginIsRefused() async throws {
        let f = try await GitFixture()
        let u = SourceUpdater(build: try await f.build(), options: f.options(canonical: true))   // the real matcher
        guard case .refused(let m) = await u.eligibility(fetch: false) else { return XCTFail() }
        XCTAssertTrue(m.contains("not the canonical repository https://github.com/zyfvhcfh87-rgb/nemo-engine"), m)
        // the canonical https / ssh URLs pass the origin check (fetch: false — no network)
        for url in ["https://github.com/zyfvhcfh87-rgb/nemo-engine.git", "git@github.com:zyfvhcfh87-rgb/nemo-engine.git"] {
            try await f.git(["-C", f.work, "remote", "set-url", "origin", url])
            guard case .upToDate = await u.eligibility(fetch: false) else { return XCTFail(url) }
        }
        try await f.git(["-C", f.work, "remote", "remove", "origin"])
        guard case .refused(let n) = await u.eligibility(fetch: false) else { return XCTFail() }
        XCTAssertTrue(n.contains("no 'origin' remote"), n)
    }

    func testWrongBranchOrDetachedIsRefused() async throws {
        let f = try await GitFixture()
        let u = SourceUpdater(build: try await f.build(), options: f.options())
        try await f.git(["-C", f.work, "switch", "--quiet", "-c", "feature"])
        guard case .refused(let m) = await u.eligibility() else { return XCTFail() }
        XCTAssertTrue(m.contains("branch 'feature', not main"), m)
        try await f.git(["-C", f.work, "switch", "--quiet", "--detach", "main"])
        guard case .refused(let d) = await u.eligibility() else { return XCTFail() }
        XCTAssertTrue(d.contains("detached HEAD"), d)
    }

    func testDivergedOrAheadIsRefused() async throws {
        let f = try await GitFixture()
        let u = SourceUpdater(build: try await f.build(), options: f.options())
        try await f.commitLocally("local.txt", "l", "local work")
        guard case .refused(let ahead) = await u.eligibility() else { return XCTFail() }
        XCTAssertTrue(ahead.contains("1 commit ahead of origin/main"), ahead)
        try await f.publish("up.txt", "u", "upstream work")
        guard case .refused(let div) = await u.eligibility() else { return XCTFail() }
        XCTAssertTrue(div.contains("diverged") && div.contains("1 local, 1 new commits") && div.contains("never force"), div)
        // install refuses too, the checkout stays where it was
        let before = try await f.head(f.work)
        let rec = HookRecorder()
        guard case .refused = await u.install(.update, hooks: rec.hooks, progress: { _ in }) else { return XCTFail() }
        let v9 = try await f.head(f.work)
        XCTAssertEqual(v9, before)
        XCTAssertEqual(rec.log, [])
    }

    // MARK: install

    func testUpdateAndRestartSuccess() async throws {
        let f = try await GitFixture()
        let build = try await f.build()
        let u = SourceUpdater(build: build, options: f.options(), now: { Date(timeIntervalSince1970: 1_800_000_000) })
        try await f.publish("feature.txt", "x", "feat: upstream")
        let upstream = try await f.head(f.seed)
        let rec = HookRecorder()
        rec.intent = .eager
        let ev = EventLog()
        let out = await u.install(.update, hooks: rec.hooks, progress: { ev.add($0) })
        XCTAssertEqual(out, .relaunched(app: f.work + "/build/NemoEngine.app", commit: String(upstream.prefix(7))))
        XCTAssertEqual(ev.stages, [.checking, .stoppingServer, .pulling, .building, .relaunching])
        XCTAssertEqual(rec.log, ["capture", "stop", "relaunch"], "server captured + stopped before the pull; never restored")
        let v10 = try await f.head(f.work)
        XCTAssertEqual(v10, upstream, "fast-forwarded to origin/main")
        XCTAssertEqual(rec.relaunched?.0.path, f.work + "/build/NemoEngine.app")
        XCTAssertEqual(rec.relaunched?.1, RelaunchMarker(start: .eager, fromCommit: build.commit, at: Date(timeIntervalSince1970: 1_800_000_000)))
        XCTAssertTrue(ev.lines.contains("== engine: make -f tests/diag.mk nemo (fake)"), "the build log is streamed")
        XCTAssertTrue(ev.lines.contains { $0.hasPrefix("built /") && $0.hasSuffix("/work/build/NemoEngine.app") }, "\(ev.lines)")   // $PWD may be /private/var/…
        XCTAssertTrue(FileManager.default.isExecutableFile(atPath: f.work + "/build/NemoEngine.app/Contents/MacOS/NemoEngine"))
        // an idle-unloaded server comes back lazy
        try await f.publish("more.txt", "y", "feat: more")
        let rec2 = HookRecorder()
        rec2.intent = .lazy
        guard case .relaunched = await u.install(.update, hooks: rec2.hooks, progress: { _ in }) else { return XCTFail() }
        XCTAssertEqual(rec2.relaunched?.1.start, .lazy)
    }

    func testBuildFailureKeepsTheOldAppAndOffersRebuild() async throws {
        let f = try await GitFixture()
        let build = try await f.build()
        let failing = SourceUpdater(build: build, options: f.options(extraEnv: ["NEMO_FAKE_BUILD_FAIL": "1"]))
        try await f.publish("feature.txt", "x", "feat: upstream")
        let rec = HookRecorder()
        rec.intent = .eager
        let ev = EventLog()
        let out = await failing.install(.update, hooks: rec.hooks, progress: { ev.add($0) })
        guard case .failed(let stage, let msg, let tail, let canRebuild) = out else { return XCTFail("\(out)") }
        XCTAssertEqual(stage, .building)
        XCTAssertTrue(msg.contains("exit 3") && msg.contains("keeps running") && msg.contains("Rebuild & Restart"), msg)
        XCTAssertTrue(tail.contains { $0.contains("error: synthetic build failure") }, "\(tail)")
        XCTAssertTrue(canRebuild)
        XCTAssertEqual(rec.log, ["capture", "stop", "restore:eager"], "no relaunch; the old app restarts its server")
        XCTAssertNil(rec.relaunched)
        XCTAssertEqual(ev.stages.last, .building)
        // the tree is pulled but unbuilt: the Rebuild & Restart state
        let head = try await f.head(f.work)
        let v11 = try await f.head(f.seed)
        XCTAssertEqual(head, v11)
        let v12 = await failing.eligibility(fetch: false)
        XCTAssertEqual(v12, .upToDate(head: head, needsRebuild: true))
        // Update & Restart on that state rebuilds without pulling; Rebuild & Restart does the same
        let fixed = SourceUpdater(build: build, options: f.options())
        let rec2 = HookRecorder()
        let ev2 = EventLog()
        let out2 = await fixed.install(.rebuild, hooks: rec2.hooks, progress: { ev2.add($0) })
        XCTAssertEqual(out2, .relaunched(app: f.work + "/build/NemoEngine.app", commit: String(head.prefix(7))))
        XCTAssertEqual(ev2.stages, [.checking, .stoppingServer, .building, .relaunching], "no pull")
        // nothing to do at all: refused
        let current = SourceUpdater(build: try await f.build(), options: f.options())
        guard case .refused = await current.install(.update, hooks: HookRecorder().hooks, progress: { _ in }) else { return XCTFail() }
        // rebuild while behind: use Update & Restart
        try await f.publish("z.txt", "z", "z")
        guard case .refused(let r) = await current.install(.rebuild, hooks: HookRecorder().hooks, progress: { _ in }) else { return XCTFail() }
        XCTAssertTrue(r.contains("Update & Restart"), r)
    }

    func testCancelDuringBuild() async throws {
        let f = try await GitFixture()
        let pidFile = f.dir.appendingPathComponent("build.pid").path
        let u = SourceUpdater(build: try await f.build(),
                              options: f.options(extraEnv: ["NEMO_FAKE_BUILD_SLEEP": "30", "NEMO_FAKE_BUILD_PIDFILE": pidFile]))
        try await f.publish("feature.txt", "x", "feat: upstream")
        let rec = HookRecorder()
        rec.intent = .lazy
        let ev = EventLog()
        let task = Task { await u.install(.update, hooks: rec.hooks, progress: { ev.add($0) }) }
        for _ in 0..<200 where !FileManager.default.fileExists(atPath: pidFile) { try await Task.sleep(nanoseconds: 50_000_000) }
        XCTAssertEqual(ev.stages.last, .building)
        let script = Int32(try String(contentsOfFile: pidFile, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines)) ?? 0
        let t0 = Date()
        task.cancel()
        let out = await task.value
        XCTAssertEqual(out, .cancelled(canRebuild: true))
        XCTAssertLessThan(Date().timeIntervalSince(t0), 8)
        XCTAssertEqual(rec.log, ["capture", "stop", "restore:lazy"])
        XCTAssertTrue(script > 1 && kill(script, 0) != 0, "the build script was killed")
    }

    func testPullFailureAndRelaunchFailure() async throws {
        let root = try tempDir()
        let fake = FakeRunner()
        let head = String(repeating: "a", count: 40), remote = String(repeating: "b", count: 40)
        fake.on({ $0.contains("--show-toplevel") }, 0, root.path + "\n")
        fake.on({ $0.contains("get-url") }, 0, "https://github.com/zyfvhcfh87-rgb/nemo-engine.git\n")
        fake.on({ $0.contains("--porcelain") }, 0, "")
        fake.on({ $0.contains("symbolic-ref") }, 0, "main\n")
        fake.on({ $0.contains("fetch") }, 0, "")
        fake.on({ $0.suffix(1) == ["HEAD"] && $0.contains("rev-parse") }, 0, head + "\n")
        fake.on({ $0.contains("--verify") }, 0, remote + "\n")
        fake.on({ $0.last == "HEAD..refs/remotes/origin/main" && $0.contains("--count") }, 0, "1\n")
        fake.on({ $0.last == "refs/remotes/origin/main..HEAD" }, 0, "0\n")
        fake.on({ $0.contains("log") }, 0, "bbbbbbb upstream\n")
        fake.on({ $0.contains("pull") }, 128, "fatal: Not possible to fast-forward, aborting.\n")
        let u = SourceUpdater(build: BuildInfo(version: "0.1.0", commit: "aaaaaaa", sourceRoot: root.path), runner: fake)
        let v13 = await u.eligibility()
        XCTAssertEqual(v13, .behind(SourcePlan(root: root.path, behind: 1, head: head, remote: remote, titles: ["bbbbbbb upstream"])))
        let rec = HookRecorder()
        let out = await u.install(.update, hooks: rec.hooks, progress: { _ in })
        guard case .failed(let stage, let msg, let tail, let canRebuild) = out else { return XCTFail("\(out)") }
        XCTAssertEqual(stage, .pulling)
        XCTAssertTrue(msg.contains("Nothing was changed"), msg)
        XCTAssertEqual(tail, ["fatal: Not possible to fast-forward, aborting."])
        XCTAssertFalse(canRebuild)
        XCTAssertEqual(rec.log, ["capture", "stop", "restore:eager"])
        XCTAssertFalse(fake.log.contains { $0.contains(where: { $0.hasSuffix("build_gui.sh") }) }, "no build after a failed pull")
        // the fetch itself fails (offline): a failure, not a refusal
        let off = FakeRunner()
        off.rules = fake.rules.filter { !$0.match(["fetch"]) }
        off.on({ $0.contains("fetch") }, 128, "fatal: unable to access 'https://github.com/…': Could not resolve host: github.com\n")
        let u2 = SourceUpdater(build: u.build, runner: off)
        guard case .failed(let m) = await u2.eligibility() else { return XCTFail() }
        XCTAssertTrue(m.contains("git fetch origin main failed") && m.contains("Could not resolve host"), m)
    }

    func testRelaunchFailureRestoresTheServer() async throws {
        let f = try await GitFixture()
        let u = SourceUpdater(build: try await f.build(), options: f.options())
        try await f.publish("feature.txt", "x", "feat")
        let rec = HookRecorder()
        rec.relaunchError = NSError(domain: "LS", code: -10810, userInfo: [NSLocalizedDescriptionKey: "launch failed"])
        let out = await u.install(.update, hooks: rec.hooks, progress: { _ in })
        guard case .failed(let stage, let msg, _, let canRebuild) = out else { return XCTFail("\(out)") }
        XCTAssertEqual(stage, .relaunching)
        XCTAssertTrue(msg.contains("could not be opened") && msg.contains("build/NemoEngine.app"), msg)
        XCTAssertTrue(canRebuild)
        XCTAssertEqual(rec.log, ["capture", "stop", "relaunch", "restore:eager"])
    }

    func testDefaultEnvironment() {
        let e = SourceUpdater.defaultEnvironment(["PATH": "/usr/bin:/bin", "GIT_DIR": "/elsewhere/.git", "HOME": "/Users/x"])
        XCTAssertEqual(e["GIT_TERMINAL_PROMPT"], "0")
        XCTAssertNil(e["GIT_DIR"])
        XCTAssertEqual(e["HOME"], "/Users/x")
        let path = e["PATH"]!.split(separator: ":").map(String.init)
        XCTAssertEqual(Array(path.prefix(2)), ["/usr/bin", "/bin"])
        XCTAssertTrue(path.contains("/opt/homebrew/bin") && path.contains("/usr/sbin"))
        XCTAssertEqual(Set(path).count, path.count, "no duplicates")
    }
}
