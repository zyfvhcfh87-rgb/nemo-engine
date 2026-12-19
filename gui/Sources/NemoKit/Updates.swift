import Darwin
import Foundation

// In-app update check (docs/design-gui-app.md §11, P5). v1 is source-checkout mode only: the
// channel defaults to `main` (compare the embedded commit with GitHub's main), `releases` stays on
// the designed path (releases/latest; 404 = "no releases yet"). Only GitHub hosts are contacted
// (HostAllowlist, redirects included); checks are cheap GETs with short timeouts, carry no
// telemetry, and automatic checks fail silently. Installing lives in SourceUpdater.swift.

// MARK: - build identity

/// What the app was built from: scripts/build_gui.sh writes `CFBundleShortVersionString` (= VERSION),
/// `NemoBuildCommit` (git short hash, `-dirty` when the tree had changes) and `NemoSourceRoot` (the
/// checkout's absolute path; empty = not a source build) into Info.plist.
public struct BuildInfo: Sendable, Equatable {
    public static let versionKey = "CFBundleShortVersionString"
    public static let commitKey = "NemoBuildCommit"
    public static let sourceRootKey = "NemoSourceRoot"

    public var version: String
    public var commit: String
    public var sourceRoot: String

    public init(version: String, commit: String, sourceRoot: String = "") {
        self.version = version
        self.commit = commit
        self.sourceRoot = sourceRoot
    }

    /// From an Info.plist dictionary (`Bundle.main.infoDictionary`). Unsubstituted `__X__` placeholders
    /// (a plist that did not go through build_gui.sh) count as absent.
    public init(infoDictionary d: [String: Any]) {
        func value(_ k: String) -> String {
            let s = (d[k] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            return s.hasPrefix("__") && s.hasSuffix("__") ? "" : s
        }
        self.init(version: value(Self.versionKey), commit: value(Self.commitKey), sourceRoot: value(Self.sourceRootKey))
    }

    /// The running app's identity.
    public static var main: BuildInfo { BuildInfo(infoDictionary: Bundle.main.infoDictionary ?? [:]) }

    public var isDirty: Bool { commit.hasSuffix("-dirty") }

    /// The hex commit hash without `-dirty`, lower-cased; "" when the build carries none ("unknown", "").
    public var commitHash: String {
        let h = isDirty ? String(commit.dropLast(6)) : commit
        guard h.count >= 4, h.count <= 64, h.allSatisfy(\.isHexDigit) else { return "" }
        return h.lowercased()
    }

    public var shortCommit: String { String(commitHash.prefix(7)) }
    public var hasCommit: Bool { !commitHash.isEmpty }
    public var isSourceBuild: Bool { !sourceRoot.isEmpty }
    public var semver: SemVer? { SemVer(version) }

    /// The "dev build" badge (§11): following `main`, built from a dirty tree, or no release version.
    public func isDevBuild(channel: UpdateChannel) -> Bool { channel == .main || isDirty || semver == nil }

    /// "0.1.0 (f4b68ab-dirty)" — the menu / About line.
    public var displayVersion: String {
        let v = version.isEmpty ? "dev" : version
        return "\(v) (\(commit.isEmpty ? "source" : commit))"
    }
}

/// `MAJOR.MINOR.PATCH[-pre][+build]`, an optional leading `v`; ordered by semver precedence.
public struct SemVer: Sendable, Comparable, CustomStringConvertible {
    public let major: Int
    public let minor: Int
    public let patch: Int
    public let prerelease: [String]

    public init?(_ text: String) {
        var s = Substring(text.trimmingCharacters(in: .whitespaces))
        if s.first == "v" || s.first == "V" { s = s.dropFirst() }
        if let plus = s.firstIndex(of: "+") { s = s[..<plus] }
        var pre: [String] = []
        if let dash = s.firstIndex(of: "-") {
            pre = s[s.index(after: dash)...].split(separator: ".", omittingEmptySubsequences: false).map(String.init)
            guard !pre.isEmpty, pre.allSatisfy({ !$0.isEmpty }) else { return nil }
            s = s[..<dash]
        }
        let parts = s.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count == 3, parts.allSatisfy({ !$0.isEmpty && $0.allSatisfy(\.isASCII) && $0.allSatisfy(\.isNumber) }),
              let a = Int(parts[0]), let b = Int(parts[1]), let c = Int(parts[2]) else { return nil }
        major = a
        minor = b
        patch = c
        prerelease = pre
    }

    public var description: String {
        "\(major).\(minor).\(patch)" + (prerelease.isEmpty ? "" : "-" + prerelease.joined(separator: "."))
    }

    public static func == (a: SemVer, b: SemVer) -> Bool {
        a.major == b.major && a.minor == b.minor && a.patch == b.patch && a.prerelease == b.prerelease
    }

    public static func < (a: SemVer, b: SemVer) -> Bool {
        if a.major != b.major { return a.major < b.major }
        if a.minor != b.minor { return a.minor < b.minor }
        if a.patch != b.patch { return a.patch < b.patch }
        // a release outranks its pre-releases
        if a.prerelease.isEmpty || b.prerelease.isEmpty { return !a.prerelease.isEmpty && b.prerelease.isEmpty }
        for (x, y) in zip(a.prerelease, b.prerelease) where x != y {
            switch (Int(x), Int(y)) {
            case let (i?, j?): return i < j
            case (.some, nil): return true    // numeric identifiers sort first
            case (nil, .some): return false
            case (nil, nil): return x < y
            }
        }
        return a.prerelease.count < b.prerelease.count
    }
}

// MARK: - the canonical repository and the host allowlist

public enum CanonicalRepo {
    public static let owner = "zyfvhcfh87-rgb"
    public static let name = "nemo-engine"
    public static var slug: String { "\(owner)/\(name)" }
    public static let webURL = "https://github.com/zyfvhcfh87-rgb/nemo-engine"
    public static let apiBase = URL(string: "https://api.github.com")!

    /// The https and ssh spellings of the canonical repository (`.git` and a trailing `/` optional;
    /// owner and name compare case-insensitively, as GitHub does).
    public static func matchesOrigin(_ url: String) -> Bool {
        let t = url.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        for prefix in ["https://github.com/", "git@github.com:", "ssh://git@github.com/"] where t.hasPrefix(prefix) {
            var p = String(t.dropFirst(prefix.count))
            if p.hasSuffix("/") { p.removeLast() }
            if p.hasSuffix(".git") { p.removeLast(4) }
            return p == slug.lowercased()
        }
        return false
    }
}

/// §11 security: the update checker talks to `https://api.github.com`, the repository's pages under
/// `https://github.com/zyfvhcfh87-rgb/nemo-engine` and `https://objects.githubusercontent.com` (release
/// assets) — plus a base URL a test injects explicitly. Everything else, redirects included, is refused.
public struct HostAllowlist: Sendable {
    public var extraBases: [URL]

    public init(extraBases: [URL] = []) { self.extraBases = extraBases }

    public func allows(_ url: URL) -> Bool {
        guard let c = URLComponents(url: url, resolvingAgainstBaseURL: false),
              let scheme = c.scheme?.lowercased(), let host = c.host?.lowercased(), !host.isEmpty,
              c.user == nil, c.password == nil else { return false }
        if scheme == "https", c.port == nil || c.port == 443 {
            switch host {
            case "api.github.com", "objects.githubusercontent.com": return true
            case "github.com":
                let p = c.path.lowercased()
                let base = "/" + CanonicalRepo.slug.lowercased()
                return p == base || p == base + ".git" || p.hasPrefix(base + "/")
            default: break
            }
        }
        for b in extraBases {
            guard let bc = URLComponents(url: b, resolvingAgainstBaseURL: false), bc.scheme?.lowercased() == scheme,
                  bc.host?.lowercased() == host, Self.port(bc) == Self.port(c) else { continue }
            let bp = bc.path.hasSuffix("/") ? String(bc.path.dropLast()) : bc.path
            if bp.isEmpty || c.path == bp || c.path.hasPrefix(bp + "/") { return true }
        }
        return false
    }

    private static func port(_ c: URLComponents) -> Int {
        c.port ?? (c.scheme?.lowercased() == "https" ? 443 : 80)
    }

    /// A base URL the diagnostic mode / tests may inject: plain loopback only (never a remote host).
    public static func isLoopbackTestBase(_ url: URL) -> Bool {
        guard let c = URLComponents(url: url, resolvingAgainstBaseURL: false), let s = c.scheme?.lowercased(),
              s == "http" || s == "https", c.user == nil, c.password == nil else { return false }
        return ["127.0.0.1", "localhost", "::1"].contains(c.host?.lowercased() ?? "")
    }
}

// MARK: - transport

public struct HTTPResponse: Sendable, Equatable {
    public var status: Int
    public var body: Data
    public var headers: [String: String]   // lower-cased names

    public init(status: Int, body: Data, headers: [String: String] = [:]) {
        self.status = status
        self.body = body
        self.headers = headers
    }
}

public enum UpdateCheckError: Error, Sendable, Equatable, CustomStringConvertible {
    case hostNotAllowed(String)
    case redirectBlocked(String)
    case http(Int, String)
    case network(String)
    case badResponse(String)
    case noCommit

    public var description: String {
        switch self {
        case .hostNotAllowed(let h): return "refused to contact \(h) (only GitHub hosts are allowed)"
        case .redirectBlocked(let h): return "a redirect to \(h) was blocked (only GitHub hosts are allowed)"
        case .http(let s, let m): return "GitHub answered \(s)" + (m.isEmpty ? "" : ": \(m)")
        case .network(let m): return m
        case .badResponse(let m): return "unexpected answer from GitHub (\(m))"
        case .noCommit:
            return "this build carries no commit hash (it was not built by scripts/build_gui.sh), so it cannot be compared with main"
        }
    }
}

/// One GET. The production transport is URLSessionUpdateTransport; tests inject fakes.
public protocol UpdateTransport: Sendable {
    func get(_ url: URL, headers: [String: String], timeout: TimeInterval) async throws -> HTTPResponse
}

/// URLSession (ephemeral: no cookies, no cache) behind the host allowlist; redirects to hosts outside it
/// are not followed and surface as `UpdateCheckError.redirectBlocked`.
public final class URLSessionUpdateTransport: UpdateTransport, @unchecked Sendable {
    public let allowlist: HostAllowlist
    private let session: URLSession

    public init(allowlist: HostAllowlist) {
        self.allowlist = allowlist
        let cfg = URLSessionConfiguration.ephemeral
        cfg.requestCachePolicy = .reloadIgnoringLocalCacheData
        cfg.urlCache = nil
        cfg.httpCookieStorage = nil
        cfg.httpShouldSetCookies = false
        cfg.waitsForConnectivity = false
        cfg.timeoutIntervalForRequest = 10
        cfg.timeoutIntervalForResource = 20
        session = URLSession(configuration: cfg)
    }

    deinit { session.invalidateAndCancel() }

    private final class RedirectGuard: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
        let allowlist: HostAllowlist
        init(_ a: HostAllowlist) { allowlist = a }
        func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                        newRequest request: URLRequest) async -> URLRequest? {
            guard let u = request.url, allowlist.allows(u) else { return nil }   // nil: the 3xx itself is returned
            return request
        }
    }

    public func get(_ url: URL, headers: [String: String], timeout: TimeInterval) async throws -> HTTPResponse {
        guard allowlist.allows(url) else { throw UpdateCheckError.hostNotAllowed(url.host ?? url.absoluteString) }
        var r = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: min(10, max(0.1, timeout)))
        r.httpMethod = "GET"
        for (k, v) in headers { r.setValue(v, forHTTPHeaderField: k) }
        let data: Data
        let resp: URLResponse
        do {
            (data, resp) = try await session.data(for: r, delegate: RedirectGuard(allowlist))
        } catch let e as URLError {
            throw UpdateCheckError.network(Self.describe(e))
        } catch {
            throw UpdateCheckError.network("\(error.localizedDescription)")
        }
        guard let h = resp as? HTTPURLResponse else { throw UpdateCheckError.badResponse("not HTTP") }
        var hdrs: [String: String] = [:]
        for (k, v) in h.allHeaderFields {
            if let ks = k as? String { hdrs[ks.lowercased()] = "\(v)" }
        }
        if (300..<400).contains(h.statusCode) {
            let loc = hdrs["location"].flatMap { URL(string: $0, relativeTo: url) }
            throw UpdateCheckError.redirectBlocked(loc?.host ?? hdrs["location"] ?? "an unknown host")
        }
        if let final = h.url, !allowlist.allows(final) { throw UpdateCheckError.redirectBlocked(final.host ?? "?") }
        return HTTPResponse(status: h.statusCode, body: data, headers: hdrs)
    }

    static func describe(_ e: URLError) -> String {
        switch e.code {
        case .notConnectedToInternet, .networkConnectionLost, .dataNotAllowed: return "offline"
        case .timedOut: return "timed out"
        case .cannotFindHost, .dnsLookupFailed: return "cannot resolve the host"
        case .cannotConnectToHost: return "cannot connect"
        case .secureConnectionFailed, .serverCertificateUntrusted, .serverCertificateHasBadDate,
             .serverCertificateNotYetValid, .serverCertificateHasUnknownRoot:
            return "TLS failure"
        case .cancelled: return "cancelled"
        default: return e.localizedDescription
        }
    }
}

// MARK: - results

public struct UpdateInfo: Sendable, Equatable {
    public enum Kind: String, Sendable { case commit, release }

    public var kind: Kind
    /// What `app.updates.skipped_version` stores: the full commit sha (main) or the release tag.
    public var key: String
    /// Release version without the `v` (releases only).
    public var version: String?
    public var date: Date?
    /// The newest commit's first line, or the release name.
    public var headline: String?
    /// Release notes (releases), or the newest commit's full message (main).
    public var notes: String?
    /// Titles of the commits the build is behind (newest first; at most 30), when known.
    public var commitTitles: [String]
    /// Commits on main the build does not have (nil = unknown: GitHub could not compare).
    public var behindBy: Int?
    /// Commits in the build that main does not have (> 0 = diverged).
    public var aheadBy: Int?
    public var htmlURL: String?
    /// Release asset `NemoEngine-<ver>.zip` and its size (releases; informational in v1).
    public var assetName: String?
    public var assetSize: Int64?

    public init(kind: Kind, key: String, version: String? = nil, date: Date? = nil, headline: String? = nil, notes: String? = nil,
                commitTitles: [String] = [], behindBy: Int? = nil, aheadBy: Int? = nil, htmlURL: String? = nil,
                assetName: String? = nil, assetSize: Int64? = nil) {
        self.kind = kind
        self.key = key
        self.version = version
        self.date = date
        self.headline = headline
        self.notes = notes
        self.commitTitles = commitTitles
        self.behindBy = behindBy
        self.aheadBy = aheadBy
        self.htmlURL = htmlURL
        self.assetName = assetName
        self.assetSize = assetSize
    }

    /// Short form for the UI: 7-char sha or the tag.
    public var displayKey: String { kind == .commit ? String(key.prefix(7)) : key }

    /// The badge line: "Update available — 3 commits behind" / "Update available — version 0.2.0".
    public var summary: String {
        switch kind {
        case .release: return "Update available — version \(version ?? key)"
        case .commit:
            guard let n = behindBy else { return "Update available — main is at \(displayKey)" }
            return "Update available — \(n) commit\(n == 1 ? "" : "s") behind"
        }
    }
}

public enum UpdateCheckResult: Sendable, Equatable {
    /// Nothing newer. `dev`: the build follows main, is dirty, or ahead of main (the dev-build badge).
    case upToDate(dev: Bool)
    case available(UpdateInfo)
    /// Channel `releases` and the repository has no published release yet (informational).
    case noReleases
    case error(String)

    public var info: UpdateInfo? {
        if case .available(let i) = self { return i }
        return nil
    }

    public var isError: Bool {
        if case .error = self { return true }
        return false
    }
}

// MARK: - checker

/// The §11 check. Pure apart from the injected transport: GET `commits/main` (+ `compare`) or
/// `releases/latest` under `baseURL/repos/<owner>/<repo>/`.
public struct UpdateChecker: Sendable {
    public static let maxTimeout: TimeInterval = 10

    public var build: BuildInfo
    public var channel: UpdateChannel
    public var baseURL: URL
    public var timeout: TimeInterval
    public let transport: any UpdateTransport

    /// `baseURL` other than api.github.com joins the allowlist (tests / the diagnostic mode only).
    public init(build: BuildInfo, channel: UpdateChannel, baseURL: URL = CanonicalRepo.apiBase,
                transport: (any UpdateTransport)? = nil, timeout: TimeInterval = 8) {
        self.build = build
        self.channel = channel
        self.baseURL = baseURL
        self.timeout = min(Self.maxTimeout, max(0.1, timeout))
        let extra = baseURL == CanonicalRepo.apiBase ? [] : [baseURL]
        self.transport = transport ?? URLSessionUpdateTransport(allowlist: HostAllowlist(extraBases: extra))
    }

    public var headers: [String: String] {
        ["Accept": "application/vnd.github+json",
         "User-Agent": "NemoEngine/\(build.version.isEmpty ? "dev" : build.version)",
         "X-GitHub-Api-Version": "2022-11-28"]
    }

    public func url(_ path: String) -> URL {
        baseURL.appendingPathComponent("repos/\(CanonicalRepo.slug)/" + path)
    }

    public func check() async -> UpdateCheckResult {
        do {
            switch channel {
            case .main: return try await checkMain()
            case .releases: return try await checkReleases()
            }
        } catch let e as UpdateCheckError {
            return .error(e.description)
        } catch {
            return .error("\(error)")
        }
    }

    private func getJSON(_ path: String, allow404: Bool = false) async throws -> JSONValue? {
        let r = try await transport.get(url(path), headers: headers, timeout: timeout)
        if r.status == 404 && allow404 { return nil }
        let body = try? JSONValue.parse(r.body)
        guard r.status == 200 else {
            throw UpdateCheckError.http(r.status, String((body?["message"]?.stringValue ?? "").prefix(200)))
        }
        guard let b = body, b.objectValue != nil else { throw UpdateCheckError.badResponse("not a JSON object") }
        return b
    }

    // channel main: GitHub's main vs the embedded commit
    private func checkMain() async throws -> UpdateCheckResult {
        guard build.hasCommit else { throw UpdateCheckError.noCommit }
        guard let j = try await getJSON("commits/main") else { throw UpdateCheckError.badResponse("no body") }
        guard let sha = j["sha"]?.stringValue?.lowercased(), sha.count == 40, sha.allSatisfy(\.isHexDigit) else {
            throw UpdateCheckError.badResponse("commits/main has no sha")
        }
        if sha.hasPrefix(build.commitHash) { return .upToDate(dev: true) }
        let message = j["commit"]?["message"]?.stringValue
        let date = Self.date(j["commit"]?["committer"]?["date"]?.stringValue ?? j["commit"]?["author"]?["date"]?.stringValue)
        var info = UpdateInfo(kind: .commit, key: sha, date: date, headline: message.map(Self.firstLine), notes: message,
                              htmlURL: j["html_url"]?.stringValue)
        // how far behind (optional): compare/<embedded>...<main>; a commit GitHub does not know (a local,
        // unpushed build) leaves the count unknown
        if let c = try? await getJSON("compare/\(build.commitHash)...\(sha)") {
            let status = c["status"]?.stringValue ?? ""
            let ahead = c["ahead_by"]?.intValue.map { Int($0) }    // main's commits the build lacks
            let behind = c["behind_by"]?.intValue.map { Int($0) }  // the build's commits main lacks
            switch status {
            case "identical": return .upToDate(dev: true)
            case "behind": return .upToDate(dev: true)              // the build is ahead of main
            default:
                info.behindBy = ahead
                info.aheadBy = behind
                let titles = (c["commits"]?.arrayValue ?? []).compactMap { $0["commit"]?["message"]?.stringValue }.map(Self.firstLine)
                info.commitTitles = Array(titles.reversed().prefix(30))   // the API lists oldest first
            }
        }
        return .available(info)
    }

    // channel releases: releases/latest vs CFBundleShortVersionString
    private func checkReleases() async throws -> UpdateCheckResult {
        guard let j = try await getJSON("releases/latest", allow404: true) else { return .noReleases }
        guard let tag = j["tag_name"]?.stringValue, !tag.isEmpty else { throw UpdateCheckError.badResponse("release without tag_name") }
        guard let latest = SemVer(tag) else { throw UpdateCheckError.badResponse("release tag \(tag) is not a version") }
        if let cur = build.semver, !(cur < latest) { return .upToDate(dev: build.isDirty) }
        let ver = latest.description
        let assetName = "NemoEngine-\(ver).zip"
        let asset = (j["assets"]?.arrayValue ?? []).first { $0["name"]?.stringValue == assetName }
        return .available(UpdateInfo(
            kind: .release, key: tag, version: ver, date: Self.date(j["published_at"]?.stringValue),
            headline: j["name"]?.stringValue.flatMap { $0.isEmpty ? nil : $0 } ?? tag, notes: j["body"]?.stringValue,
            htmlURL: j["html_url"]?.stringValue, assetName: assetName, assetSize: asset?["size"]?.intValue))
    }

    static func firstLine(_ s: String) -> String {
        String(s.split(separator: "\n", maxSplits: 1, omittingEmptySubsequences: false).first ?? "")
            .trimmingCharacters(in: .whitespaces)
    }

    static func date(_ s: String?) -> Date? {
        guard let s else { return nil }
        return ISO8601DateFormatter().date(from: s)
    }
}

// MARK: - presentation (skip, silence)

public enum UpdateTrigger: Sendable { case automatic, manual }

/// What the UI does with a result: automatic checks never show errors (offline/DNS/HTTP → nothing), a
/// skipped update hides the badge and the notification but "Check for Updates…" still shows it.
public struct UpdatePresentation: Sendable, Equatable {
    /// Dashboard / menu badge; nil = none.
    public var badge: String?
    /// Post a system notification (automatic checks, once per update key, not for dirty builds).
    public var notify: Bool
    /// The calm line a manual check shows ("up to date", "could not check …"); nil for automatic checks.
    public var message: String?
    /// The update in this result was skipped by the user.
    public var skipped: Bool

    public init(badge: String? = nil, notify: Bool = false, message: String? = nil, skipped: Bool = false) {
        self.badge = badge
        self.notify = notify
        self.message = message
        self.skipped = skipped
    }

    public static func isSkipped(_ info: UpdateInfo, skippedVersion: String?) -> Bool {
        guard let s = skippedVersion?.lowercased(), !s.isEmpty else { return false }
        let k = info.key.lowercased()
        if k == s { return true }
        switch info.kind {
        case .commit: return s.count >= 7 && k.hasPrefix(s)
        case .release:
            if let a = SemVer(k), let b = SemVer(s) { return a == b }
            return false
        }
    }

    public static func make(_ r: UpdateCheckResult, trigger: UpdateTrigger, skippedVersion: String?, build: BuildInfo,
                            alreadyNotifiedKey: String? = nil) -> UpdatePresentation {
        let manual = trigger == .manual
        switch r {
        case .available(let i):
            let skipped = isSkipped(i, skippedVersion: skippedVersion)
            return UpdatePresentation(
                badge: skipped ? nil : i.summary,
                notify: !manual && !skipped && !build.isDirty && alreadyNotifiedKey != i.key,
                message: manual && skipped ? "You skipped this update (\(i.displayKey)). It stays hidden until a newer one appears." : nil,
                skipped: skipped)
        case .upToDate(let dev):
            guard manual else { return UpdatePresentation() }
            let what: String
            if dev, build.hasCommit {
                what = "NemoEngine is up to date (dev build \(build.commit), main)."
            } else {
                what = "NemoEngine \(build.version.isEmpty ? "" : build.version + " ")is up to date."
            }
            return UpdatePresentation(message: what)
        case .noReleases:
            guard manual else { return UpdatePresentation() }
            return UpdatePresentation(message: "No releases have been published yet. Set Settings → Updates → Channel to main to follow commits on main.")
        case .error(let m):
            guard manual else { return UpdatePresentation() }   // automatic checks fail silently
            return UpdatePresentation(message: "Could not check for updates (\(m)). Nothing changed; try again later.")
        }
    }
}

// MARK: - schedule + persisted state

/// UserDefaults-backed update state (injectable suite for tests): the last successful check, the last
/// notified update, and the relaunch marker an update leaves for the next instance.
public final class UpdateDefaults: @unchecked Sendable {
    public static let lastCheckKey = "updates.lastCheckAt"
    public static let notifiedKey = "updates.notifiedKey"
    public static let relaunchKey = "pendingStartServerAfterUpdate"

    public let defaults: UserDefaults

    public init(_ defaults: UserDefaults = .standard) { self.defaults = defaults }

    public var lastCheckAt: Date? {
        get { defaults.object(forKey: Self.lastCheckKey) as? Date }
        set { defaults.set(newValue, forKey: Self.lastCheckKey) }
    }

    public var notifiedKey: String? {
        get { defaults.string(forKey: Self.notifiedKey) }
        set { defaults.set(newValue, forKey: Self.notifiedKey) }
    }

    public func setRelaunchMarker(_ m: RelaunchMarker?) {
        if let m, let d = try? JSONEncoder().encode(m) {
            defaults.set(d, forKey: Self.relaunchKey)
        } else {
            defaults.removeObject(forKey: Self.relaunchKey)
        }
    }

    public func peekRelaunchMarker() -> RelaunchMarker? {
        guard let d = defaults.data(forKey: Self.relaunchKey) else { return nil }
        return try? JSONDecoder().decode(RelaunchMarker.self, from: d)
    }

    /// Reads and clears the marker; nil when absent or older than `maxAge` (a relaunch that never
    /// happened must not start the server days later).
    public func consumeRelaunchMarker(now: Date = Date(), maxAge: TimeInterval = 600) -> RelaunchMarker? {
        let m = peekRelaunchMarker()
        defaults.removeObject(forKey: Self.relaunchKey)
        guard let m, now.timeIntervalSince(m.at) <= maxAge, now.timeIntervalSince(m.at) >= -60 else { return nil }
        return m
    }
}

/// `app.updates.check`: off | launch (once, shortly after startup) | daily (at launch and on a timer when
/// the last successful check is ≥ 24 h old). Never blocks startup.
public struct UpdateScheduler: Sendable {
    public static let dailyInterval: TimeInterval = 24 * 3600
    /// How long after launch the automatic check runs (the server start goes first).
    public static let launchDelay: TimeInterval = 5
    /// Timer granularity while `daily`.
    public static let tick: TimeInterval = 3600

    public var mode: UpdateCheckMode
    public var store: UpdateDefaults
    public var now: @Sendable () -> Date

    public init(mode: UpdateCheckMode, store: UpdateDefaults, now: @escaping @Sendable () -> Date = { Date() }) {
        self.mode = mode
        self.store = store
        self.now = now
    }

    private var dailyDue: Bool {
        guard let last = store.lastCheckAt else { return true }
        let age = now().timeIntervalSince(last)
        return age >= Self.dailyInterval || age < -300   // the clock went back: check again
    }

    public func dueAtLaunch() -> Bool {
        switch mode {
        case .off: return false
        case .launch: return true
        case .daily: return dailyDue
        }
    }

    /// A timer tick while the app runs: only `daily` re-checks.
    public func dueOnTick() -> Bool { mode == .daily && dailyDue }

    /// Seconds until the next daily check is due (nil unless `daily`).
    public func secondsUntilDue() -> TimeInterval? {
        guard mode == .daily else { return nil }
        guard let last = store.lastCheckAt else { return 0 }
        return max(0, last.addingTimeInterval(Self.dailyInterval).timeIntervalSince(now()))
    }

    /// Record a check that reached GitHub (errors are not recorded, so an offline launch retries later).
    public func record(_ r: UpdateCheckResult) {
        if !r.isError { store.lastCheckAt = now() }
    }
}

/// What the relaunched instance does with the server (§11 Restart rule): start it again and load the model
/// if it was loaded, start it lazy if it was idle-unloaded, leave it stopped if it was stopped.
public struct RelaunchMarker: Codable, Sendable, Equatable {
    public enum ServerStart: String, Codable, Sendable { case none, lazy, eager }

    public var start: ServerStart
    public var fromCommit: String
    public var at: Date

    public init(start: ServerStart, fromCommit: String, at: Date = Date()) {
        self.start = start
        self.fromCommit = fromCommit
        self.at = at
    }

    public static func intent(phase: ServerPhase, processAlive: Bool) -> ServerStart {
        guard processAlive else { return .none }
        switch phase {
        case .ready, .busy, .loading: return .eager
        case .unloaded, .unloading, .starting, .error: return .lazy
        case .stopping, .stopped: return .none
        }
    }
}

/// The relaunch handshake: the new instance gets `--nemo-relaunch-after <pid>` and waits for the old
/// instance to exit before the single-instance check (otherwise it would activate the old one and quit).
public enum RelaunchArgs {
    public static let flag = "--nemo-relaunch-after"

    public static func parentPid(_ args: [String]) -> Int32? {
        guard let i = args.firstIndex(of: flag), i + 1 < args.count, let p = Int32(args[i + 1]), p > 1 else { return nil }
        return p
    }

    /// Polls until `pid` is gone (or `timeout`); true when it exited.
    @discardableResult
    public static func waitForExit(pid: Int32, timeout: TimeInterval = 20) -> Bool {
        let end = Date().addingTimeInterval(timeout)
        while Date() < end {
            if Darwin.kill(pid, 0) != 0 && errno == ESRCH { return true }
            usleep(100_000)
        }
        return false
    }
}

// MARK: - diagnostic mode (tests/gui_smoke.sh)

/// `NemoEngine --update-check-json [--update-base-url http://127.0.0.1:PORT/…] [--update-channel main|releases]
/// [--build-commit X] [--build-version V]`: one check without any UI, the result as one JSON line on stdout,
/// exit 0 (2 = usage). The base URL override accepts loopback only, so the mode cannot be pointed at a
/// remote host; it never installs anything.
public enum UpdateDiagnostic {
    public static let flag = "--update-check-json"

    public static func requested(_ args: [String]) -> Bool { args.contains(flag) }

    public static func run(arguments args: [String], build b: BuildInfo, skippedVersion: String? = nil) async -> (output: String, code: Int32) {
        var build = b
        var base = CanonicalRepo.apiBase
        var channel = UpdateChannel.main
        var timeout: TimeInterval = 8
        var i = args.firstIndex(of: flag).map { $0 + 1 } ?? args.count
        while i < args.count {
            let k = args[i]
            let v = i + 1 < args.count ? args[i + 1] : ""
            switch k {
            case "--update-base-url":
                guard let u = URL(string: v), HostAllowlist.isLoopbackTestBase(u) else {
                    return (#"{"error":"--update-base-url must be a loopback http(s) URL"}"#, 2)
                }
                base = u
            case "--update-channel":
                guard let c = UpdateChannel(rawValue: v) else { return (#"{"error":"--update-channel must be main or releases"}"#, 2) }
                channel = c
            case "--update-timeout":
                guard let t = Double(v), t > 0 else { return (#"{"error":"--update-timeout must be > 0"}"#, 2) }
                timeout = t
            case "--build-commit": build.commit = v
            case "--build-version": build.version = v
            default:
                i += 1
                continue
            }
            i += 2
        }
        let r = await UpdateChecker(build: build, channel: channel, baseURL: base, timeout: timeout).check()
        let auto = UpdatePresentation.make(r, trigger: .automatic, skippedVersion: skippedVersion, build: build)
        let manual = UpdatePresentation.make(r, trigger: .manual, skippedVersion: skippedVersion, build: build)
        var o: [(String, JSONValue)] = []
        switch r {
        case .upToDate(let dev):
            o = [("result", "up_to_date"), ("dev", .bool(dev))]
        case .available(let info):
            o = [("result", "available"), ("kind", .string(info.kind.rawValue)), ("key", .string(info.key)),
                 ("behind", info.behindBy.map { JSONValue.int(Int64($0)) } ?? .null),
                 ("ahead", info.aheadBy.map { JSONValue.int(Int64($0)) } ?? .null),
                 ("headline", info.headline.map { JSONValue.string($0) } ?? .null),
                 ("titles", .array(info.commitTitles.map { JSONValue.string($0) })), ("summary", .string(info.summary))]
        case .noReleases:
            o = [("result", "no_releases")]
        case .error(let m):
            o = [("result", "error"), ("error", .string(m))]
        }
        o += [("channel", .string(channel.rawValue)),
              ("build", .object(JSONObject([("version", .string(build.version)), ("commit", .string(build.commit)),
                                            ("source_root", .string(build.sourceRoot))]))),
              ("auto", .object(JSONObject([("badge", auto.badge.map { JSONValue.string($0) } ?? .null), ("notify", .bool(auto.notify)),
                                           ("message", auto.message.map { JSONValue.string($0) } ?? .null)]))),
              ("manual_message", manual.message.map { JSONValue.string($0) } ?? .null)]
        return (JSONValue.object(JSONObject(o)).serialized(pretty: false), 0)
    }
}
