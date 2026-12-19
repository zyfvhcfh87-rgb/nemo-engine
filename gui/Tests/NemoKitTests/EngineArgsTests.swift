import XCTest

@testable import NemoKit

final class EngineArgsTests: XCTestCase {
    /// The server's own flag lists, read from the C++ sources.
    func serverFlags() throws -> (serve: [String: Bool], common: [String: Bool]) {
        let serve = Repo.flags(in: try Repo.cppFunction("src/server/config.cpp", signature: "void parse_serve_args("))
        let common = Repo.flags(in: try Repo.cppFunction("src/app/engine_host.cpp", signature: "bool parse_common_option("))
        return (serve, common)
    }

    /// EngineArgs' accepted-flag tables are exactly the server's (names and value-taking).
    func testAcceptedFlagsMatchTheServerSources() throws {
        let (serve, common) = try serverFlags()
        XCTAssertGreaterThan(serve.count, 15)
        XCTAssertGreaterThan(common.count, 45)
        // log flags are pre-scanned in parse_serve_args too; the serve table is the dispatch chain
        let serveDispatch = serve.filter { !["--log-file", "--log-level", "--summary-file"].contains($0.key) }
        XCTAssertEqual(EngineArgs.serveFlags, serveDispatch, "serve flags drifted from src/server/config.cpp")
        XCTAssertEqual(EngineArgs.commonFlags, common, "common flags drifted from src/app/engine_host.cpp")
    }

    func testDefaultConfigIsJustTheDocument() throws {
        let argv = try EngineArgs.build(NemoConfig(), configPath: "/cfg/config.json")
        XCTAssertEqual(argv, ["serve", "--config", "/cfg/config.json"])
        let withBundle = try EngineArgs.build(NemoConfig(), configPath: "/c.json", kernelsDir: "/App.app/Contents/Resources",
                                              logFile: "/logs/engine.jsonl")
        XCTAssertEqual(withBundle, ["serve", "--config", "/c.json", "--kernels-dir", "/App.app/Contents/Resources",
                                    "--log-file", "/logs/engine.jsonl"])
    }

    func testEveryEmittedFlagIsAcceptedByTheServer() throws {
        let (serve, common) = try serverFlags()
        // the log flags are pre-scanned in parse_serve_args (argv[i + 1], no val()); they are
        // dispatched by parse_common_option, whose entry says they take a value
        let server = serve.merging(common) { _, b in b }
        var c = NemoConfig()
        var a = c.model.advanced
        a.denseWarmThreads = 4
        a.residentAtLoad = false
        a.swDense = .all
        a.mmaDense = 0
        a.mmaXs = true
        a.specDepth = 3
        a.lookupNgram = 4
        a.lookupMinNgram = 1
        a.mtp2Thresh = 0.5
        a.mtp2Q2Thresh = 0.25
        a.arenaWarmFile = "~/w.bin"
        a.arenaWarmInterval = 30
        a.kernelsDir = "~/src/nemo-engine"
        a.tekken = "/t/tekken.json"
        a.stallFactor = 2.5
        c.model.advanced = a
        let argv = try EngineArgs.build(c, configPath: "/c.json", kernelsDir: "/bundle/Resources", logFile: "/l.jsonl",
                                        extra: ["--port", "0", "--arena-mb", "1"], home: "/Users/t")
        var i = 1
        var seen: [String] = []
        while i < argv.count {
            let f = argv[i]
            let takes = try XCTUnwrap(server[f], "server does not accept \(f)")
            seen.append(f)
            i += takes ? 2 : 1
        }
        XCTAssertEqual(i, argv.count)
        XCTAssertEqual(seen.count, Set(seen).count, "no flag twice: \(seen)")
        let joined = argv.joined(separator: " ")
        XCTAssertTrue(joined.contains("--kernels-dir /Users/t/src/nemo-engine"), "Advanced kernels dir wins over the bundle")
        XCTAssertFalse(joined.contains("/bundle/Resources"))
        XCTAssertTrue(joined.contains("--mma-dense off"))
        XCTAssertTrue(joined.contains("--resident-at-load off"))
        XCTAssertTrue(joined.contains("--arena-warm-file /Users/t/w.bin"))
        XCTAssertTrue(joined.contains("--arena-warm-interval 30"))
        XCTAssertTrue(joined.contains("--mtp2-thresh 0.5"))
        XCTAssertTrue(joined.contains("--stall-factor 2.5"))
        XCTAssertTrue(joined.hasSuffix("--port 0 --arena-mb 1"))
    }

    func testValidateRejectsUnknownAndSecrets() {
        XCTAssertThrowsError(try EngineArgs.validate(["serve", "--frobnicate", "1"])) { e in
            XCTAssertTrue("\(e)".contains("--frobnicate"))
        }
        XCTAssertThrowsError(try EngineArgs.validate(["serve", "--api-key", "sk"])) { e in
            XCTAssertTrue("\(e)".contains("environment"))
        }
        XCTAssertThrowsError(try EngineArgs.validate(["serve", "--ctx"]))
        XCTAssertThrowsError(try EngineArgs.validate(["chat", "--ctx", "1"]))
        XCTAssertThrowsError(try EngineArgs.build(NemoConfig(), configPath: "/c", extra: ["--max-tokens-x", "1"]))
        XCTAssertNoThrow(try EngineArgs.validate(["serve", "--no-prefetch", "--ctx", "2048", "--help"]))
        // chat-only flags are not serve flags
        XCTAssertThrowsError(try EngineArgs.validate(["serve", "--prompt", "x"]))
    }

    func testEnvironmentCarriesSecretsOnlyByEnv() {
        let base = ["PATH": "/usr/bin", "NEMO_API_KEY": "stale", "NEMO_ADMIN_TOKEN": "old"]
        let e = EngineArgs.environment(base: base, adminToken: "tok", apiKey: nil)
        XCTAssertEqual(e["NEMO_ADMIN_TOKEN"], "tok")
        XCTAssertNil(e["NEMO_API_KEY"], "an inherited key must not silently turn auth on")
        XCTAssertEqual(e["PATH"], "/usr/bin")
        XCTAssertEqual(EngineArgs.environment(base: base, adminToken: "t", apiKey: "k")["NEMO_API_KEY"], "k")
        XCTAssertEqual(EngineArgs.number(60), "60")
        XCTAssertEqual(EngineArgs.number(0.35), "0.35")
    }

    /// The GUI writes exactly the `model.advanced.*` keys of design §4 "Advanced" (the P4 contract's names),
    /// and nothing else under `model.advanced`.
    func testAdvancedKeysAreTheDesignTable() throws {
        guard case .object(let adv)? = NemoConfig().toJSON()["model"]?["advanced"] else { return XCTFail("advanced") }
        XCTAssertEqual(adv.keys.map { "model.advanced." + $0 }, EngineArgs.advancedConfigKeys)
        // design §4: "**Advanced (collapsed, all reload):** `--io-threads` (4) · `--no-prefetch` · …" → key names
        let design = try Repo.text("docs/design-gui-app.md")
        let start = try XCTUnwrap(design.range(of: "**Advanced (collapsed, all reload):**"))
        let end = try XCTUnwrap(design.range(of: "**Not exposed**", range: start.upperBound..<design.endIndex))
        let para = String(design[start.upperBound..<end.lowerBound])
        let re = try NSRegularExpression(pattern: #"`--([a-z0-9-]+)`"#)
        let ns = para as NSString
        let keys = re.matches(in: para, range: NSRange(location: 0, length: ns.length)).map { m -> String in
            let flag = ns.substring(with: m.range(at: 1))
            switch flag {
            case "no-prefetch": return "model.advanced.prefetch"
            case "mtp-append": return "model.advanced.mtp_append_kv_only"   // bool key: false = full, true = kv
            default: return "model.advanced." + flag.replacingOccurrences(of: "-", with: "_")
            }
        }
        XCTAssertEqual(keys, EngineArgs.advancedConfigKeys)
    }

    /// Against the server parser on this tree: a P4 parser reads every advanced key (then the legacy set is inert
    /// via `ServerCapabilities`); a P1–P3 parser reads five, and `legacyFlagOnlyConfigKeys` must be exactly the
    /// rest, each with an argv flag.
    func testFlagOnlyKeysMatchTheServer() throws {
        let src = try Repo.text("src/server/config.cpp")
        let re = try NSRegularExpression(pattern: #"d\.field\(adv, "model\.advanced", "([a-z0-9_]+)""#)
        let ns = src as NSString
        let serverRead = Set(re.matches(in: src, range: NSRange(location: 0, length: ns.length)).map {
            "model.advanced." + ns.substring(with: $0.range(at: 1))
        })
        XCTAssertGreaterThanOrEqual(serverRead.count, 5)
        let written = Set(EngineArgs.advancedConfigKeys)
        XCTAssertTrue(serverRead.isSubset(of: written), "the server reads advanced keys the GUI does not write: \(serverRead.subtracting(written))")
        if serverRead == written {
            // P4 parser: everything is reload tier on such a server
            let all = Array(written).sorted()
            XCTAssertEqual(ConfigTiers.reload(all, caps: ServerCapabilities(p4: true)), all)
            XCTAssertEqual(ConfigTiers.restart(needsRestart: [], needsReload: all, caps: ServerCapabilities(p4: true)), [])
        } else {
            XCTAssertEqual(EngineArgs.legacyFlagOnlyConfigKeys, written.subtracting(serverRead))
        }
        XCTAssertTrue(EngineArgs.legacyFlagOnlyConfigKeys.isSubset(of: written))
        // every flag-only knob changed from its default reaches argv
        var c = NemoConfig()
        c.model.advanced.denseWarmThreads += 1; c.model.advanced.residentAtLoad.toggle(); c.model.advanced.mmaXs.toggle()
        c.model.advanced.specDepth += 1; c.model.advanced.lookupNgram += 1; c.model.advanced.lookupMinNgram += 1
        c.model.advanced.mtp2Thresh += 0.1; c.model.advanced.mtp2Q2Thresh += 0.1; c.model.advanced.arenaWarmFile = "/a.bin"
        c.model.advanced.arenaWarmInterval += 1; c.model.advanced.kernelsDir = "/k"; c.model.advanced.tekken = "/t.json"
        c.model.advanced.stallFactor += 1; c.model.advanced.mmaDense = c.model.advanced.mmaDense == 0 ? 1 : 0
        c.model.advanced.swDense = c.model.advanced.swDense == .off ? .multi : .off
        c.model.advanced.arenaPolicy = .slru; c.model.advanced.arenaSlruProtected = 0.5
        let argv = try EngineArgs.build(c, configPath: "/c.json")
        for k in EngineArgs.legacyFlagOnlyConfigKeys {
            let flag = "--" + k.dropFirst("model.advanced.".count).replacingOccurrences(of: "_", with: "-")
            XCTAssertTrue(argv.contains(flag), "\(k) → \(flag) missing from \(argv)")
        }
    }
}
