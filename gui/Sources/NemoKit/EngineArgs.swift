import Foundation

/// config → argv for `nemo serve` (design §6 "Process management"): `serve --config <path>`
/// carries every setting the server reads from the document; flags are used only for what the
/// document cannot express (the kernel root of the bundle, the log file) plus the Advanced engine
/// knobs that differ from the engine default (`advancedFlags`; since P4 the server also reads every
/// model.advanced.* key from the document and applies it at the next load, so these flags only
/// set the same values at startup). Precedence on the server is flags > config file > defaults.
///
/// Secrets never go on argv: the API key travels in env NEMO_API_KEY, the admin token in env
/// NEMO_ADMIN_TOKEN (`validate` rejects `--api-key`).
public enum EngineArgs {
    /// Flags `parse_serve_args` (src/server/config.cpp) handles itself; value = takes an argument.
    public static let serveFlags: [String: Bool] = [
        "--config": true, "--help": false, "-h": false, "--host": true, "--port": true, "--queue": true,
        "--max-body-mb": true, "--api-key": true, "--max-tokens": true, "--reasoning-effort": true,
        "--reasoning-history": true, "--reasoning-expose": true, "--sampling-policy": true,
        "--accept-any-model": true, "--alias": true, "--cors-origin": true, "--load-on-start": true,
        "--idle-min": true, "--autoload": true, "--arena-mb": true,
        // P4
        "--slots": true, "--respect-dev-lock": true, "--dev-lock-dir": true, "--lock-file": true,
    ]

    /// Flags of `app::parse_common_option` (src/app/engine_host.cpp), shared with chat / bench.
    public static let commonFlags: [String: Bool] = [
        "--weights-dir": true, "--backend": true, "--log-file": true, "--log-level": true, "--kernel-events": true,
        "--summary-file": true, "--chunk": true, "--ctx": true, "--arena-mb": true, "--io-threads": true,
        "--no-prefetch": false, "--prefetch-depth": true, "--prefetch-width": true, "--no-demand-request": false,
        "--demote-unused-prefetch": false, "--io-nocache": false, "--arena-warm": true, "--no-arena-warm": false,
        "--arena-warm-file": true, "--arena-warm-save": true, "--arena-warm-interval": true,
        "--arena-warm-prefetched": true, "--dense-warm-threads": true, "--resident-at-load": true,
        "--expert-waves": true, "--grouped-experts": true, "--tiled-dense": true, "--sw-dense": true,
        "--mma-dense": true, "--mma-xs": true, "--lm-head": true, "--lm-head-check": false, "--dense": true,
        "--dense-skip": true, "--dense-wide": true, "--dense-check": false, "--mtp": true, "--mtp-depth": true,
        "--spec": true, "--spec-depth": true, "--lookup-ngram": true, "--lookup-min-ngram": true,
        "--mtp2-thresh": true, "--mtp2-q2-thresh": true, "--temp": true, "--top-p": true, "--min-p": true,
        "--seed": true, "--kernels-dir": true, "--tekken": true, "--stall-factor": true,
    ]

    /// Everything `nemo serve` accepts (flag → takes a value).
    public static var acceptedFlags: [String: Bool] { serveFlags.merging(commonFlags) { a, _ in a } }

    /// Never on argv (design §8: secrets by environment only).
    public static let forbiddenFlags: Set<String> = ["--api-key"]

    /// `model.advanced.*` keys the server does not read from config.json (a change would need a process
    /// restart, not a model reload). Empty since P4: config.cpp reads every Advanced key (the server itself
    /// reports `model.advanced.tekken` as restart tier).
    public static let flagOnlyConfigKeys: Set<String> = []

    /// `model.*` keys the GUI stores that nothing reads. Empty since P4 (`model.respect_dev_lock` and
    /// `model.slots` are read and applied at the next load).
    public static let storedOnlyConfigKeys: Set<String> = []

    public struct Error: Swift.Error, Equatable, CustomStringConvertible {
        public let message: String
        public var description: String { message }
    }

    /// The full argv (without the executable): `serve --config <path> [--kernels-dir D] [--log-file F]
    /// [advanced flags…] [extra…]`. `extra` is for callers that need an override the document
    /// cannot express (the headless smoke passes `--port 0 --arena-mb 1`); it is validated too.
    public static func build(_ c: NemoConfig, configPath: String, kernelsDir: String? = nil, logFile: String? = nil,
                             extra: [String] = [], home: String = NSHomeDirectory()) throws -> [String] {
        var argv = ["serve", "--config", configPath]
        let a = c.model.advanced
        if !a.kernelsDir.isEmpty {
            argv += ["--kernels-dir", expandTilde(a.kernelsDir, home: home)]
        } else if let k = kernelsDir, !k.isEmpty {
            argv += ["--kernels-dir", k]
        }
        if let f = logFile, !f.isEmpty { argv += ["--log-file", f] }
        argv += advancedFlags(c, home: home)
        argv += extra
        try validate(argv)
        return argv
    }

    /// Advanced knobs that are flags only, emitted when they differ from the engine default
    /// (src/app/engine_host.hpp `Opts`).
    public static func advancedFlags(_ c: NemoConfig, home: String = NSHomeDirectory()) -> [String] {
        let a = c.model.advanced
        let d = NemoConfig.Advanced()
        var f: [String] = []
        if a.denseWarmThreads != d.denseWarmThreads { f += ["--dense-warm-threads", String(a.denseWarmThreads)] }
        if a.residentAtLoad != d.residentAtLoad { f += ["--resident-at-load", a.residentAtLoad ? "on" : "off"] }
        if a.swDense != d.swDense { f += ["--sw-dense", a.swDense.rawValue] }
        if a.mmaDense != d.mmaDense { f += ["--mma-dense", a.mmaDense == 0 ? "off" : String(a.mmaDense)] }
        if a.mmaXs != d.mmaXs { f += ["--mma-xs", a.mmaXs ? "on" : "off"] }
        if a.specDepth != d.specDepth { f += ["--spec-depth", String(a.specDepth)] }
        if a.lookupNgram != d.lookupNgram { f += ["--lookup-ngram", String(a.lookupNgram)] }
        if a.lookupMinNgram != d.lookupMinNgram { f += ["--lookup-min-ngram", String(a.lookupMinNgram)] }
        if a.mtp2Thresh != d.mtp2Thresh { f += ["--mtp2-thresh", number(a.mtp2Thresh)] }
        if a.mtp2Q2Thresh != d.mtp2Q2Thresh { f += ["--mtp2-q2-thresh", number(a.mtp2Q2Thresh)] }
        if !a.arenaWarmFile.isEmpty { f += ["--arena-warm-file", expandTilde(a.arenaWarmFile, home: home)] }
        if a.arenaWarmInterval != d.arenaWarmInterval { f += ["--arena-warm-interval", number(a.arenaWarmInterval)] }
        if !a.tekken.isEmpty { f += ["--tekken", expandTilde(a.tekken, home: home)] }
        if a.stallFactor != d.stallFactor { f += ["--stall-factor", number(a.stallFactor)] }
        return f
    }

    /// Every flag must be one `nemo serve` accepts, value-taking flags need a value, and no
    /// secret may appear.
    public static func validate(_ argv: [String]) throws {
        guard argv.first == "serve" else { throw Error(message: "argv must start with the serve subcommand") }
        let accepted = acceptedFlags
        var i = 1
        while i < argv.count {
            let a = argv[i]
            if forbiddenFlags.contains(a) {
                throw Error(message: "\(a) must not be passed on argv (secrets go through the environment)")
            }
            guard let takesValue = accepted[a] else { throw Error(message: "nemo serve does not accept '\(a)'") }
            if takesValue {
                guard i + 1 < argv.count else { throw Error(message: "missing value for \(a)") }
                i += 2
            } else {
                i += 1
            }
        }
    }

    /// Decimal as the engine's strtod reads it ("0.6", "60", "1e-05").
    static func number(_ d: Double) -> String {
        if d == d.rounded(), abs(d) < 1e15 { return String(Int64(d)) }
        return "\(d)"
    }

    /// The environment for the child: the parent's, minus any inherited secret, plus the admin
    /// token and (when the API key is on) the key.
    public static func environment(base: [String: String] = ProcessInfo.processInfo.environment, adminToken: String,
                                   apiKey: String?) -> [String: String] {
        var e = base
        e.removeValue(forKey: "NEMO_API_KEY")
        e.removeValue(forKey: "NEMO_ADMIN_TOKEN")
        e["NEMO_ADMIN_TOKEN"] = adminToken
        if let k = apiKey, !k.isEmpty { e["NEMO_API_KEY"] = k }
        return e
    }
}
