import Foundation

/// config → argv for `nemo serve` (design §6 "Process management"): `serve --config <path>`
/// carries every setting the server reads from the document; flags are used only for what the
/// document cannot express (the kernel root of the bundle, the log file) and, for P1–P3 servers, the
/// Advanced engine knobs beyond model.advanced.{io_threads,prefetch,prefetch_depth,prefetch_width,dense_skip}.
/// Precedence on the server is flags > config file > defaults, so a flag is only emitted when it
/// differs from the engine default — the document stays the single source of truth for the rest.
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
        // P4 (server side): the GUI writes model.slots / model.respect_dev_lock to config.json instead
        "--slots": true, "--respect-dev-lock": true, "--dev-lock-dir": true, "--lock-file": true,
    ]

    /// Flags of `app::parse_common_option` (src/app/engine_host.cpp), shared with chat / bench.
    public static let commonFlags: [String: Bool] = [
        "--weights-dir": true, "--backend": true, "--log-file": true, "--log-level": true, "--kernel-events": true,
        "--summary-file": true, "--chunk": true, "--prefill-block": true, "--ctx": true, "--arena-mb": true, "--memory-target-gb": true,
        "--memory-reserve-gb": true, "--io-threads": true,
        "--no-prefetch": false, "--prefetch-depth": true, "--prefetch-width": true, "--prefetch-vote": true,
        "--prefetch-vote-min-n": true, "--prefetch-top-b": true, "--prefetch-budget": true, "--prefetch-first-moe": true,
        "--mtp-append": true,
        "--no-demand-request": false,
        "--demote-unused-prefetch": true, "--io-nocache": false, "--arena-warm": true, "--no-arena-warm": false,
        "--arena-warm-file": true, "--arena-warm-save": true, "--arena-warm-interval": true, "--arena-restore-pct": true,
        "--arena-warm-prefetched": true, "--dense-warm-threads": true, "--resident-at-load": true,
        "--expert-waves": true, "--grouped-experts": true, "--tiled-dense": true, "--sw-dense": true,
        "--mma-dense": true, "--mma-dense-small": true, "--mma-xs": true, "--mma-experts": true, "--mma-experts-xs": true, "--lm-head": true, "--lm-head-check": false, "--dense": true,
        "--dense-skip": true, "--dense-wide": true, "--dense-check": false, "--mtp": true, "--mtp-depth": true,
        "--spec": true, "--spec-depth": true, "--lookup-ngram": true, "--lookup-min-ngram": true,
        "--mtp2-thresh": true, "--mtp2-q2-thresh": true, "--temp": true, "--top-p": true, "--min-p": true,
        "--seed": true, "--kernels-dir": true, "--tekken": true, "--stall-factor": true,
        "--arena-policy": true, "--arena-slru-protected": true, "--arena-trace": true,
        "--wide-small-tb": true, "--spec-cost-d1": true, "--spec-cost-d2": true,
        "--spec-gate-close": true, "--spec-gate-close-flat": true, "--spec-cost-calib": true,
        "--spec-gate-backoff": true, "--prefix-checkpoints": true, "--prefix-persist": true,
        "--prefix-persist-file": true, "--prefix-spill": true, "--prefix-spill-file": true,
        "--prefix-spill-min-tokens": true,
    ]

    /// Everything `nemo serve` accepts (flag → takes a value).
    public static var acceptedFlags: [String: Bool] { serveFlags.merging(commonFlags) { a, _ in a } }

    /// Never on argv (design §8: secrets by environment only).
    public static let forbiddenFlags: Set<String> = ["--api-key"]

    /// Every `model.advanced.*` key of design §4 "Advanced (collapsed, all reload)", in document order. The
    /// GUI writes exactly these (P4 contract: the server reads all of them, reload tier).
    public static let advancedConfigKeys: [String] = [
        "io_threads", "prefetch", "prefetch_depth", "prefetch_width", "dense_skip", "dense_warm_threads",
        "resident_at_load", "sw_dense", "mma_dense", "mma_xs", "spec_depth", "lookup_ngram", "lookup_min_ngram",
        "mtp2_thresh", "mtp2_q2_thresh", "arena_warm_file", "arena_warm_interval", "arena_restore_pct", "kernels_dir", "tekken", "stall_factor",
        "arena_policy", "arena_slru_protected", "prefix_persist", "prefix_persist_file", "prefix_checkpoints",
        "prefix_spill", "prefix_spill_file", "prefix_spill_min_tokens",
        "prefetch_vote", "prefetch_vote_min_n", "prefetch_top_b", "prefetch_budget", "prefetch_first_moe",
        "demote_unused_prefetch", "mtp_append_kv_only", "prefill_block", "mma_experts", "mma_experts_xs",
        "mma_dense_small",
    ].map { "model.advanced." + $0 }

    /// P1–P3 servers (src/server/config.cpp before P4) read only io_threads, prefetch, prefetch_depth,
    /// prefetch_width and dense_skip from `model.advanced`. The other knobs reach such a server only as argv
    /// flags (`advancedFlags`), so there a change needs a process restart. A P4 server reads them all
    /// (`ServerCapabilities.p4`), and `ConfigTiers` then ignores this set; delete it with `advancedFlags` once
    /// pre-P4 servers no longer matter.
    public static let legacyFlagOnlyConfigKeys: Set<String> = Set([
        "dense_warm_threads", "resident_at_load", "sw_dense", "mma_dense", "mma_xs", "spec_depth", "lookup_ngram",
        "lookup_min_ngram", "mtp2_thresh", "mtp2_q2_thresh", "arena_warm_file", "arena_warm_interval", "kernels_dir",
        "tekken", "stall_factor", "arena_policy", "arena_slru_protected",
    ].map { "model.advanced." + $0 })

    /// `model.*` keys a P1–P3 server ignores (no reload or restart applies them there). A P4 server acts on
    /// `model.respect_dev_lock` (it takes the dev real-run lock while loaded).
    public static let legacyStoredOnlyConfigKeys: Set<String> = ["model.respect_dev_lock"]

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

    /// The knobs of `legacyFlagOnlyConfigKeys` as flags, emitted when they differ from the engine default
    /// (src/app/engine_host.hpp `Opts`). A P4 server also reads them from config.json; the flag carries the
    /// same value at start (flags > config), and a later `PUT /admin/config` overrides it for the next load.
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
        if a.arenaPolicy != d.arenaPolicy { f += ["--arena-policy", a.arenaPolicy.rawValue] }
        if a.arenaSlruProtected != d.arenaSlruProtected { f += ["--arena-slru-protected", number(a.arenaSlruProtected)] }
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
