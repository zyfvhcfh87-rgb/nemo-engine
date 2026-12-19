import Darwin
import Foundation

// Source-checkout install (docs/design-gui-app.md §11, mode 2 — the only install mode in v1):
// "Update & Restart" = verify the checkout (clean, origin = the canonical repo, on main, behind
// origin/main by a fast-forward) → stop the server gracefully → `git pull --ff-only origin main` →
// `scripts/build_gui.sh` (log streamed) → open the rebuilt build/NemoEngine.app and quit. Never on a
// dirty tree, never forced; a failed build keeps this app running and offers "Rebuild & Restart".
// Everything external goes through an injected CommandRunner and InstallHooks, so tests drive it
// with temporary git repositories and fake hooks. The release-bundle mode (download + replace) is
// designed (§11) but not implemented: a build without NemoSourceRoot reports `.unavailable`.

// MARK: - command runner

public struct CommandResult: Sendable, Equatable {
    /// Exit status; 128 + N when killed by signal N; 127 when the command could not be started.
    public var status: Int32
    /// stdout + stderr, combined in arrival order (the tail when very long).
    public var output: String
    public var timedOut: Bool
    public var cancelled: Bool

    public init(status: Int32, output: String, timedOut: Bool = false, cancelled: Bool = false) {
        self.status = status
        self.output = output
        self.timedOut = timedOut
        self.cancelled = cancelled
    }

    public var ok: Bool { status == 0 && !timedOut && !cancelled }
    public var trimmed: String { output.trimmingCharacters(in: .whitespacesAndNewlines) }
    public var lines: [String] { output.split(separator: "\n", omittingEmptySubsequences: true).map(String.init) }
}

public protocol CommandRunner: Sendable {
    /// Runs `argv[0]` (an absolute path) with `argv[1...]`, no shell. stdout and stderr are combined and
    /// delivered line by line to `onLine`. The timeout or the calling Task's cancellation kills the
    /// whole process group (a build's `make` / `swift` children included).
    func run(_ argv: [String], cwd: String?, environment: [String: String], timeout: TimeInterval,
             onLine: (@Sendable (String) -> Void)?) async -> CommandResult
}

/// posix_spawn in a new process group, stdin = /dev/null, every other fd closed in the child.
public struct PosixCommandRunner: CommandRunner {
    /// Combined output kept in the result (the head is dropped beyond this).
    public var maxOutputBytes = 1 << 20

    public init() {}

    private final class Run: @unchecked Sendable {
        let lock = NSLock()
        var pid: pid_t = 0
        var exited = false
        var timedOut = false
        var cancelled = false
        var output = Data()
        let maxBytes: Int

        init(maxBytes: Int) { self.maxBytes = maxBytes }

        func append(_ d: Data) {
            lock.withLock {
                output.append(d)
                if output.count > maxBytes + maxBytes / 4 { output.removeFirst(output.count - maxBytes) }
            }
        }

        /// SIGTERM to the group, SIGKILL 3 s later (unless it exited).
        func kill(timeout: Bool = false, cancel: Bool = false) {
            let p: pid_t = lock.withLock {
                if timeout { timedOut = true }
                if cancel { cancelled = true }
                return exited ? 0 : pid
            }
            guard p > 0 else { return }
            Darwin.kill(-p, SIGTERM)
            DispatchQueue.global().asyncAfter(deadline: .now() + 3) { [self] in
                let alive = lock.withLock { !exited }
                if alive { Darwin.kill(-p, SIGKILL) }
            }
        }
    }

    public func run(_ argv: [String], cwd: String?, environment: [String: String], timeout: TimeInterval,
                    onLine: (@Sendable (String) -> Void)?) async -> CommandResult {
        guard let exe = argv.first, !exe.isEmpty else { return CommandResult(status: 127, output: "no command") }
        let state = Run(maxBytes: maxOutputBytes)
        return await withTaskCancellationHandler {
            await withCheckedContinuation { (cont: CheckedContinuation<CommandResult, Never>) in
                Thread.detachNewThread {
                    cont.resume(returning: Self.spawnAndWait(argv, cwd: cwd, environment: environment, timeout: timeout,
                                                             onLine: onLine, state: state))
                }
            }
        } onCancel: {
            state.kill(cancel: true)
        }
    }

    private static func spawnAndWait(_ argv: [String], cwd: String?, environment: [String: String], timeout: TimeInterval,
                                     onLine: (@Sendable (String) -> Void)?, state: Run) -> CommandResult {
        var fds: [Int32] = [-1, -1]
        guard pipe(&fds) == 0 else { return CommandResult(status: 127, output: "pipe failed: \(String(cString: strerror(errno)))") }
        var fa: posix_spawn_file_actions_t?
        posix_spawn_file_actions_init(&fa)
        defer { posix_spawn_file_actions_destroy(&fa) }
        posix_spawn_file_actions_addopen(&fa, 0, "/dev/null", O_RDONLY, 0)
        posix_spawn_file_actions_adddup2(&fa, fds[1], 1)
        posix_spawn_file_actions_adddup2(&fa, fds[1], 2)
        if let cwd { posix_spawn_file_actions_addchdir_np(&fa, cwd) }
        var attr: posix_spawnattr_t?
        posix_spawnattr_init(&attr)
        defer { posix_spawnattr_destroy(&attr) }
        posix_spawnattr_setflags(&attr, Int16(POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_CLOEXEC_DEFAULT | POSIX_SPAWN_SETSIGDEF | POSIX_SPAWN_SETSIGMASK))
        posix_spawnattr_setpgroup(&attr, 0)
        var dfl = sigset_t()
        sigemptyset(&dfl)
        for sig in [SIGPIPE, SIGINT, SIGTERM, SIGHUP, SIGQUIT, SIGCHLD, SIGUSR1, SIGUSR2, SIGALRM, SIGTSTP, SIGTTIN, SIGTTOU] {
            sigaddset(&dfl, sig)
        }
        posix_spawnattr_setsigdefault(&attr, &dfl)   // e.g. an ignored SIGPIPE is not inherited
        var none = sigset_t()
        sigemptyset(&none)
        posix_spawnattr_setsigmask(&attr, &none)
        let cargs = argv.map { strdup($0) } + [nil]
        let cenv = environment.map { strdup("\($0.key)=\($0.value)") } + [nil]
        defer {
            cargs.forEach { free($0) }
            cenv.forEach { free($0) }
        }
        // hold the lock across spawn so a concurrent cancel sees the pid (or `exited`)
        state.lock.lock()
        if state.cancelled {
            state.lock.unlock()
            close(fds[0])
            close(fds[1])
            return CommandResult(status: 130, output: "", cancelled: true)
        }
        var pid: pid_t = 0
        let rc = posix_spawn(&pid, argv[0], &fa, &attr, cargs, cenv)
        if rc == 0 { state.pid = pid } else { state.exited = true }
        state.lock.unlock()
        close(fds[1])
        guard rc == 0 else {
            close(fds[0])
            return CommandResult(status: 127, output: "cannot run \(argv[0]): \(String(cString: strerror(rc)))")
        }
        let timer = DispatchWorkItem { state.kill(timeout: true) }
        DispatchQueue.global().asyncAfter(deadline: .now() + max(0.05, timeout), execute: timer)
        // reader: lines to onLine, bytes to the output
        let readDone = DispatchSemaphore(value: 0)
        let rfd = fds[0]
        Thread.detachNewThread {
            var split = LineSplitter()
            var buf = [UInt8](repeating: 0, count: 16384)
            while true {
                let n = read(rfd, &buf, buf.count)
                if n < 0 && errno == EINTR { continue }
                if n <= 0 { break }
                let d = Data(buf[0..<n])
                state.append(d)
                if let onLine { split.feed(d).forEach(onLine) }
            }
            if let onLine { split.finish().forEach(onLine) }
            readDone.signal()
        }
        var st: Int32 = 0
        while waitpid(pid, &st, 0) < 0 && errno == EINTR {}
        state.lock.withLock { state.exited = true }
        timer.cancel()
        // a grandchild that escaped the group may hold the pipe: do not wait for its EOF forever
        if readDone.wait(timeout: .now() + 2) == .timedOut {
            Darwin.kill(-pid, SIGKILL)
            _ = readDone.wait(timeout: .now() + 2)
        }
        close(rfd)
        let status: Int32 = (st & 0x7f) == 0 ? (st >> 8) & 0xff : 128 + (st & 0x7f)
        return state.lock.withLock {
            CommandResult(status: status, output: String(decoding: state.output, as: UTF8.self),
                          timedOut: state.timedOut, cancelled: state.cancelled)
        }
    }
}

// MARK: - build log

/// The streamed `scripts/build_gui.sh` log: a capped ring of lines, the current `== step` marker, error
/// lines and the `built <path>` result line.
public struct BuildLog: Sendable, Equatable {
    public enum LineKind: Sendable, Equatable {
        case step(String)     // "== engine: make -f tests/diag.mk nemo" → "engine: make -f tests/diag.mk nemo"
        case error
        case warning
        case built(String)    // "built /path/build/NemoEngine.app"
        case plain
    }

    public let capacity: Int
    public private(set) var lines: [String] = []
    public private(set) var dropped = 0
    public private(set) var step: String?
    public private(set) var errors: [String] = []
    public private(set) var builtApp: String?

    public init(capacity: Int = 5000) { self.capacity = max(10, capacity) }

    public static func classify(_ line: String) -> LineKind {
        let t = line.trimmingCharacters(in: .whitespaces)
        if t.hasPrefix("== ") { return .step(String(t.dropFirst(3))) }
        if t.hasPrefix("built ") && t.hasSuffix(".app") { return .built(String(t.dropFirst(6))) }
        let l = t.lowercased()
        if l.hasPrefix("error") || l.contains(": error:") || l.contains(" error: ") || l.hasPrefix("fatal:")
            || l.hasPrefix("make: ***") || l.contains("] error ") {
            return .error
        }
        if l.contains("warning:") { return .warning }
        return .plain
    }

    public mutating func append(_ line: String) {
        lines.append(line)
        if lines.count > capacity {
            let extra = lines.count - capacity
            lines.removeFirst(extra)
            dropped += extra
        }
        switch Self.classify(line) {
        case .step(let s): step = s
        case .error:
            errors.append(line)
            if errors.count > 50 { errors.removeFirst() }
        case .built(let p): builtApp = p
        case .warning, .plain: break
        }
    }

    public func tail(_ n: Int) -> [String] { Array(lines.suffix(max(0, n))) }
}

// MARK: - eligibility

public struct SourcePlan: Sendable, Equatable {
    public var root: String
    /// Commits origin/main has that HEAD lacks.
    public var behind: Int
    public var head: String
    public var remote: String
    /// `<short> <subject>` of the incoming commits, newest first (at most 30).
    public var titles: [String]
}

public enum SourceEligibility: Sendable, Equatable {
    /// Not a source build (release-bundle mode) or the checkout is gone: this app cannot update itself.
    case unavailable(String)
    /// The checkout is not in a state an update may touch (dirty, wrong origin / branch, diverged, ahead).
    case refused(String)
    /// git itself failed (fetch offline, …).
    case failed(String)
    /// HEAD == origin/main. `needsRebuild`: the running app was built from another commit ("Rebuild & Restart").
    case upToDate(head: String, needsRebuild: Bool)
    case behind(SourcePlan)

    public var message: String {
        switch self {
        case .unavailable(let m), .refused(let m), .failed(let m): return m
        case .upToDate(let h, let rebuild):
            return rebuild
                ? "The checkout is at origin/main (\(h.prefix(7))) but this app was built from another commit: Rebuild & Restart builds it."
                : "The checkout is at origin/main (\(h.prefix(7))); nothing to update."
        case .behind(let p):
            return "\(p.behind) new commit\(p.behind == 1 ? "" : "s") on origin/main (\(p.head.prefix(7)) → \(p.remote.prefix(7)))."
        }
    }

    public var plan: SourcePlan? {
        if case .behind(let p) = self { return p }
        return nil
    }
}

public struct SourceUpdaterOptions: Sendable {
    public var git = "/usr/bin/git"
    public var bash = "/bin/bash"
    public var remote = "origin"
    public var branch = "main"
    /// Accepts the checkout's `origin` URL; tests inject a local bare repository's path.
    public var originMatches: @Sendable (String) -> Bool = CanonicalRepo.matchesOrigin
    /// The canonical repository, for messages.
    public var canonicalName = CanonicalRepo.webURL
    public var environment: [String: String] = SourceUpdater.defaultEnvironment()
    public var gitTimeout: TimeInterval = 30
    public var fetchTimeout: TimeInterval = 120
    /// Generous: a cold engine + release Swift build takes minutes.
    public var buildTimeout: TimeInterval = 3600
    /// Relative to the checkout.
    public var buildScript = "scripts/build_gui.sh"
    public var builtApp = "build/NemoEngine.app"

    public init() {}
}

// MARK: - install

public enum InstallMode: Sendable, Equatable {
    /// pull + build + relaunch
    case update
    /// build + relaunch (HEAD is already origin/main, the app is older)
    case rebuild
}

public enum InstallStage: String, Sendable, Equatable {
    case checking, stoppingServer, pulling, building, relaunching

    public var label: String {
        switch self {
        case .checking: return "Checking the checkout…"
        case .stoppingServer: return "Stopping server…"
        case .pulling: return "Pulling…"
        case .building: return "Building…"
        case .relaunching: return "Relaunching…"
        }
    }
}

public enum InstallEvent: Sendable, Equatable {
    case stage(InstallStage)
    case line(String)
}

public enum InstallOutcome: Sendable, Equatable {
    /// The rebuilt app was opened; this instance is quitting.
    case relaunched(app: String, commit: String)
    /// Nothing was touched (dirty tree, wrong branch, not behind, …).
    case refused(String)
    /// `canRebuild`: the checkout is at origin/main but unbuilt — offer "Rebuild & Restart".
    case failed(stage: InstallStage, message: String, logTail: [String], canRebuild: Bool)
    case cancelled(canRebuild: Bool)
}

/// The app side of an install (AppModel); fakes in tests.
public struct InstallHooks: Sendable {
    /// What the relaunched app should do with the server (read before it is stopped).
    public var captureServerIntent: @Sendable () async -> RelaunchMarker.ServerStart
    /// Graceful stop (SIGTERM / admin shutdown: the warm-start snapshot is saved).
    public var stopServer: @Sendable () async -> Void
    /// The update failed or was cancelled: this app keeps running; bring the server back as it was.
    public var restoreServer: @Sendable (RelaunchMarker.ServerStart) async -> Void
    /// Persist the marker, open the rebuilt bundle, quit this instance.
    public var relaunch: @Sendable (_ app: URL, _ marker: RelaunchMarker) async throws -> Void

    public init(captureServerIntent: @escaping @Sendable () async -> RelaunchMarker.ServerStart,
                stopServer: @escaping @Sendable () async -> Void,
                restoreServer: @escaping @Sendable (RelaunchMarker.ServerStart) async -> Void,
                relaunch: @escaping @Sendable (_ app: URL, _ marker: RelaunchMarker) async throws -> Void) {
        self.captureServerIntent = captureServerIntent
        self.stopServer = stopServer
        self.restoreServer = restoreServer
        self.relaunch = relaunch
    }
}

public struct SourceUpdater: Sendable {
    public let build: BuildInfo
    public let runner: any CommandRunner
    public let options: SourceUpdaterOptions
    public let now: @Sendable () -> Date

    public init(build: BuildInfo, runner: any CommandRunner = PosixCommandRunner(), options: SourceUpdaterOptions = SourceUpdaterOptions(),
                now: @escaping @Sendable () -> Date = { Date() }) {
        self.build = build
        self.runner = runner
        self.options = options
        self.now = now
    }

    public var root: String { build.sourceRoot }
    public var builtAppURL: URL { URL(fileURLWithPath: root).appendingPathComponent(options.builtApp) }

    /// The app's environment with a PATH that finds git / make / swift / codesign even when launched from
    /// Finder, no git prompts, and no inherited GIT_DIR / GIT_WORK_TREE.
    public static func defaultEnvironment(_ base: [String: String] = ProcessInfo.processInfo.environment) -> [String: String] {
        var e = base
        let std = ["/usr/bin", "/bin", "/usr/sbin", "/sbin", "/opt/homebrew/bin", "/usr/local/bin"]
        var path = (e["PATH"] ?? "").split(separator: ":").map(String.init).filter { !$0.isEmpty }
        for p in std where !path.contains(p) { path.append(p) }
        e["PATH"] = path.joined(separator: ":")
        e["GIT_TERMINAL_PROMPT"] = "0"
        e["LC_ALL"] = "C"
        for k in ["GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY"] { e.removeValue(forKey: k) }
        return e
    }

    private func git(_ args: [String], timeout: TimeInterval? = nil, onLine: (@Sendable (String) -> Void)? = nil) async -> CommandResult {
        await runner.run([options.git, "-C", root] + args, cwd: nil, environment: options.environment,
                         timeout: timeout ?? options.gitTimeout, onLine: onLine)
    }

    private static func realpath(_ p: String) -> String {
        guard let r = Darwin.realpath(p, nil) else { return p }
        defer { free(r) }
        return String(cString: r)
    }

    private static func gist(_ r: CommandResult) -> String {
        if r.timedOut { return "timed out" }
        if r.cancelled { return "cancelled" }
        let l = r.lines.suffix(3).joined(separator: " / ")
        return l.isEmpty ? "exit \(r.status)" : l
    }

    /// §11 eligibility, read-only except for `git fetch` (which only updates refs/remotes/origin/main).
    public func eligibility(fetch: Bool = true, onLine: (@Sendable (String) -> Void)? = nil) async -> SourceEligibility {
        guard build.isSourceBuild else {
            return .unavailable("This build cannot update itself: it was not built from a source checkout. Build NemoEngine from a clone of \(options.canonicalName) with scripts/build_gui.sh; Update & Restart then pulls and rebuilds that checkout.")
        }
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: root, isDirectory: &isDir), isDir.boolValue else {
            return .unavailable("The source checkout this app was built from is gone (\(root)). Rebuild the app from a checkout to enable updates.")
        }
        let top = await git(["rev-parse", "--show-toplevel"])
        guard top.ok else { return .unavailable("\(root) is not a git checkout (\(Self.gist(top))).") }
        let topPath = top.trimmed
        guard Self.realpath(topPath) == Self.realpath(root) else {
            return .unavailable("\(root) is not the top of a git checkout (the checkout is \(topPath)).")
        }
        let origin = await git(["remote", "get-url", options.remote])
        guard origin.ok, !origin.trimmed.isEmpty else {
            return .refused("The checkout has no '\(options.remote)' remote; updates only come from \(options.canonicalName).")
        }
        guard options.originMatches(origin.trimmed) else {
            return .refused("origin is \(origin.trimmed), not the canonical repository \(options.canonicalName); updates only come from there.")
        }
        let status = await git(["status", "--porcelain", "--untracked-files=normal"])
        guard status.ok else { return .failed("git status failed: \(Self.gist(status))") }
        if !status.trimmed.isEmpty {
            return .refused("uncommitted changes in \(root); commit or stash first")
        }
        let br = await git(["symbolic-ref", "--quiet", "--short", "HEAD"])
        guard br.ok else { return .refused("The checkout is on a detached HEAD, not \(options.branch); check out \(options.branch) first.") }
        guard br.trimmed == options.branch else {
            return .refused("The checkout is on branch '\(br.trimmed)', not \(options.branch); switch to \(options.branch) first (git switch \(options.branch)).")
        }
        let tracking = "refs/remotes/\(options.remote)/\(options.branch)"
        if fetch {
            let f = await git(["fetch", "--quiet", "--no-tags", options.remote, "+refs/heads/\(options.branch):\(tracking)"],
                              timeout: options.fetchTimeout, onLine: onLine)
            guard f.ok else { return .failed("git fetch \(options.remote) \(options.branch) failed: \(Self.gist(f))") }
        }
        let head = await git(["rev-parse", "HEAD"])
        let remote = await git(["rev-parse", "--verify", "--quiet", tracking])
        guard head.ok, !head.trimmed.isEmpty else { return .failed("git rev-parse HEAD failed: \(Self.gist(head))") }
        guard remote.ok, !remote.trimmed.isEmpty else { return .failed("\(options.remote)/\(options.branch) is unknown — fetch it first.") }
        let b = await git(["rev-list", "--count", "HEAD..\(tracking)"])
        let a = await git(["rev-list", "--count", "\(tracking)..HEAD"])
        guard b.ok, a.ok, let behind = Int(b.trimmed), let ahead = Int(a.trimmed) else {
            return .failed("git rev-list failed: \(Self.gist(b.ok ? a : b))")
        }
        let h = head.trimmed.lowercased()
        if behind == 0 && ahead == 0 {
            return .upToDate(head: h, needsRebuild: !build.hasCommit || !h.hasPrefix(build.commitHash))
        }
        if behind == 0 {
            return .refused("local \(options.branch) is \(ahead) commit\(ahead == 1 ? "" : "s") ahead of \(options.remote)/\(options.branch) (not pushed yet): there is nothing to pull, and updates never force.")
        }
        if ahead > 0 {
            return .refused("local \(options.branch) has diverged from \(options.remote)/\(options.branch) (\(ahead) local, \(behind) new commits): a fast-forward is impossible and updates never force. Reconcile it by hand.")
        }
        let log = await git(["log", "--format=%h %s", "-n", "30", "HEAD..\(tracking)"])
        return .behind(SourcePlan(root: root, behind: behind, head: h, remote: remote.trimmed.lowercased(),
                                  titles: log.ok ? log.lines : []))
    }

    /// Update & Restart / Rebuild & Restart. Call from a Task: cancelling it kills a running pull / build.
    public func install(_ mode: InstallMode, hooks: InstallHooks, progress: @escaping @Sendable (InstallEvent) -> Void) async -> InstallOutcome {
        let emitLine: @Sendable (String) -> Void = { progress(.line($0)) }
        progress(.stage(.checking))
        let e = await eligibility(fetch: true, onLine: emitLine)
        let pull: Bool
        switch (mode, e) {
        case (.update, .behind): pull = true
        case (_, .upToDate(_, let rebuild)):
            if mode == .update && !rebuild { return .refused(e.message) }
            pull = false
        case (.rebuild, .behind):
            return .refused("origin/main has new commits: use Update & Restart.")
        default:
            return .refused(e.message)
        }
        if Task.isCancelled { return .cancelled(canRebuild: false) }

        progress(.stage(.stoppingServer))
        let intent = await hooks.captureServerIntent()
        await hooks.stopServer()

        if pull {
            progress(.stage(.pulling))
            let r = await git(["pull", "--ff-only", "--no-rebase", "--no-edit", options.remote, options.branch],
                              timeout: options.fetchTimeout, onLine: { l in emitLine(l) })
            if !r.ok {
                await hooks.restoreServer(intent)
                let rebuild = await canRebuild()
                if r.cancelled { return .cancelled(canRebuild: rebuild) }
                return .failed(stage: .pulling,
                               message: "git pull --ff-only failed (\(Self.gist(r))). Nothing was changed: the checkout and this app are as they were.",
                               logTail: Array(r.lines.suffix(20)), canRebuild: rebuild)
            }
        }

        progress(.stage(.building))
        let collected = LockedLog()
        let script = URL(fileURLWithPath: root).appendingPathComponent(options.buildScript).path
        let r = await runner.run([options.bash, script], cwd: root, environment: options.environment, timeout: options.buildTimeout,
                                 onLine: { l in
                                     collected.append(l)
                                     emitLine(l)
                                 })
        let log = collected.snapshot(capacity: 400)
        let exe = builtAppURL.appendingPathComponent("Contents/MacOS/NemoEngine").path
        if !r.ok || !FileManager.default.isExecutableFile(atPath: exe) {
            await hooks.restoreServer(intent)
            if r.cancelled { return .cancelled(canRebuild: true) }
            let why = r.timedOut ? "timed out after \(Int(options.buildTimeout)) s"
                : r.ok ? "it finished but \(options.builtApp) is missing" : "exit \(r.status)"
            return .failed(stage: .building,
                           message: "The build failed (\(why)). This app keeps running; the checkout is pulled but not built — fix the error, then use Rebuild & Restart.",
                           logTail: log.tail(40), canRebuild: true)
        }

        progress(.stage(.relaunching))
        let head = await git(["rev-parse", "--short", "HEAD"])
        let marker = RelaunchMarker(start: intent, fromCommit: build.commit, at: now())
        do {
            try await hooks.relaunch(builtAppURL, marker)
        } catch {
            await hooks.restoreServer(intent)
            return .failed(stage: .relaunching,
                           message: "The update is built, but the new app could not be opened (\(error)). Open \(builtAppURL.path) yourself.",
                           logTail: [], canRebuild: true)
        }
        return .relaunched(app: builtAppURL.path, commit: head.ok ? head.trimmed : "")
    }

    /// HEAD == origin/main but the running app is from another commit.
    private func canRebuild() async -> Bool {
        if case .upToDate(_, true) = await eligibility(fetch: false) { return true }
        return false
    }
}

/// Lines collected from a runner callback (another thread).
private final class LockedLog: @unchecked Sendable {
    private let lock = NSLock()
    private var lines: [String] = []

    func append(_ l: String) {
        lock.withLock {
            lines.append(l)
            if lines.count > 5000 { lines.removeFirst(lines.count - 5000) }
        }
    }

    func snapshot(capacity: Int) -> BuildLog {
        var b = BuildLog(capacity: capacity)
        for l in lock.withLock({ lines }) { b.append(l) }
        return b
    }
}
