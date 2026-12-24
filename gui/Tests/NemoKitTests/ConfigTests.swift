import XCTest

@testable import NemoKit

final class ConfigTests: XCTestCase {
    /// The §4 config.json of the design decodes to exactly the app defaults (ctx 1M, arena auto, …).
    func testDesignDocumentIsTheDefault() throws {
        let blocks = try Repo.codeBlocks("docs/design-gui-app.md", from: "**Config file**", to: "## 5.")
        let json = try XCTUnwrap(blocks.first(where: { $0.lang == "json" })).text
        var issues: [String] = []
        let c = NemoConfig(json: try JSONValue.parse(json), issues: &issues)
        XCTAssertEqual(issues, [])
        XCTAssertEqual(c, NemoConfig())
        XCTAssertEqual(c.model.ctx, 1_048_576)
        XCTAssertEqual(c.model.arenaMB, .autoMax)
        XCTAssertEqual(c.network.port, 6366)
        XCTAssertEqual(c.reasoning.history, .splice)
        XCTAssertEqual(c.model.backend, .metal)
        // every key of the design document is produced by toJSON (same names)
        func keys(_ v: JSONValue, _ p: String = "") -> Set<String> {
            guard let o = v.objectValue else { return [p] }
            return o.members.reduce(into: Set<String>()) { $0.formUnion(keys($1.value, p.isEmpty ? $1.key : p + "." + $1.key)) }
        }
        let design = keys(try JSONValue.parse(json))
        let ours = keys(NemoConfig().toJSON())
        XCTAssertTrue(design.isSubset(of: ours), "missing: \(design.subtracting(ours).sorted())")
    }

    /// Every key the server's `apply_config_doc` reads is one the GUI writes (same spelling).
    func testWritesEveryKeyTheServerReads() throws {
        let src = try Repo.text("src/server/config.cpp")
        let re = try NSRegularExpression(pattern: #"d\.field\([a-z]+, "([a-z.]+)", "([a-z0-9_]+)""#)
        let ns = src as NSString
        let serverKeys = re.matches(in: src, range: NSRange(location: 0, length: ns.length)).map {
            ns.substring(with: $0.range(at: 1)) + "." + ns.substring(with: $0.range(at: 2))
        }
        XCTAssertGreaterThan(serverKeys.count, 35)
        let doc = NemoConfig().toJSON()
        for k in serverKeys {
            var v: JSONValue? = doc
            for part in k.split(separator: ".") { v = v?[String(part)] }
            XCTAssertNotNil(v, "GUI config lacks server key \(k)")
        }
    }

    func testRoundTripIsStable() throws {
        var c = NemoConfig()
        c.network.port = 7000
        c.model.ctx = 131_072
        c.model.arenaMB = .mb(16384)
        c.gen.seed = 42
        c.gen.stop = ["</s>", "\n\nUser:"]
        c.gen.temperature = 0.7
        c.model.advanced.mtp2Thresh = 0.55
        c.app.enginePath = "/opt/nemo"
        let doc = ConfigDocument(config: c)
        let text = doc.serialized()
        let back = try ConfigDocument(parsing: Data(text.utf8))
        XCTAssertEqual(back.config, c)
        XCTAssertEqual(back.issues, [])
        XCTAssertEqual(back.serialized(), text, "serialization is a fixed point")
        XCTAssertTrue(text.contains("\"temperature\": 0.7"))
        XCTAssertTrue(text.contains("\"top_p\": 1.0"), "floats stay floats")
        XCTAssertTrue(text.contains("\"ctx\": 131072"))
        XCTAssertTrue(text.contains("\"arena_mb\": 16384"))
        XCTAssertTrue(text.contains("\"seed\": 42"))
        XCTAssertTrue(NemoConfig().toJSON().serialized().contains("\"arena_mb\": \"auto-max\""))
        // perf-arena-automax: "auto-max" + the memory target / reserve keys round trip
        var am = NemoConfig()
        am.model.arenaMB = .autoMax
        am.model.memoryTargetGB = 48
        am.model.memoryReserveGB = 8
        let amText = am.toJSON().serialized()
        XCTAssertTrue(amText.contains("\"arena_mb\": \"auto-max\""), amText)
        let amBack = try ConfigDocument(parsing: Data(amText.utf8))
        XCTAssertEqual(amBack.issues, [])
        XCTAssertEqual(amBack.config.model.arenaMB, .autoMax)
        XCTAssertEqual(amBack.config.model.memoryTargetGB, 48)
        XCTAssertEqual(amBack.config.model.memoryReserveGB, 8)
        XCTAssertEqual(NemoConfig().model.memoryTargetGB, 0)
        XCTAssertEqual(NemoConfig().model.memoryReserveGB, 6)
        XCTAssertTrue(NemoConfig().toJSON().serialized().contains("\"seed\": null"))
    }

    /// P4 settings round-trip through config.json: slots, every idle.* key (on_memory_pressure is read by the
    /// app), respect_dev_lock; and the server parser on this tree knows idle.on_memory_pressure and model.slots.
    func testP4SettingsRoundTrip() throws {
        var c = NemoConfig()
        c.model.slots = 2
        c.model.ctx = 262_144
        c.model.respectDevLock = false
        c.idle.minutes = 45
        c.idle.autoload = false
        c.idle.loadOnStart = .lazy
        c.idle.onMemoryPressure = false
        let text = ConfigDocument(config: c).serialized()
        let back = try ConfigDocument(parsing: Data(text.utf8))
        XCTAssertEqual(back.issues, [])
        XCTAssertEqual(back.config, c)
        let j = back.json
        XCTAssertEqual(j["model"]?["slots"], 2)
        XCTAssertEqual(j["model"]?["respect_dev_lock"], false)
        XCTAssertEqual(j["idle"], ["minutes": 45, "autoload": false, "load_on_start": "lazy", "on_memory_pressure": false])
        // defaults: on_memory_pressure on, 1 slot
        XCTAssertEqual(NemoConfig().toJSON()["idle"]?["on_memory_pressure"], true)
        XCTAssertEqual(NemoConfig().toJSON()["model"]?["slots"], 1)
        // a hand-edited file with the wrong type keeps the default and reports it
        let bad = try ConfigDocument(parsing: Data(#"{"idle":{"on_memory_pressure":"yes"},"model":{"slots":"two"}}"#.utf8))
        XCTAssertTrue(bad.config.idle.onMemoryPressure)
        XCTAssertEqual(bad.config.model.slots, 1)
        XCTAssertEqual(Set(bad.issues.map { String($0.split(separator: ":")[0]) }), ["idle.on_memory_pressure", "model.slots"])
        let src = try Repo.text("src/server/config.cpp")
        XCTAssertTrue(src.contains(#"d.field(id, "idle", "on_memory_pressure""#), "the server accepts the key (and acts on it)")
        XCTAssertTrue(src.contains(#"d.field(mo, "model", "slots""#))
    }

    /// P5 (§11): app.updates.* — v1 defaults (channel main), round trip, null skip, old documents, bad types,
    /// validation, and the server's parser knows the same keys.
    func testUpdateSettingsRoundTripAndValidation() throws {
        let d = NemoConfig().app.updates
        XCTAssertEqual(d.check, .launch)
        XCTAssertEqual(d.channel, .main, "v1 is source-checkout mode: channel main")
        XCTAssertFalse(d.autoDownload)
        XCTAssertNil(d.skippedVersion)
        XCTAssertEqual(NemoConfig().toJSON()["app"]?["updates"],
                       ["check": "launch", "channel": "main", "auto_download": false, "skipped_version": nil])
        var c = NemoConfig()
        c.app.updates.check = .daily
        c.app.updates.channel = .releases
        c.app.updates.autoDownload = true
        c.app.updates.skippedVersion = "0123456789abcdef0123456789abcdef01234567"
        let text = ConfigDocument(config: c).serialized()
        let back = try ConfigDocument(parsing: Data(text.utf8))
        XCTAssertEqual(back.issues, [])
        XCTAssertEqual(back.config, c)
        XCTAssertEqual(back.serialized(), text)
        c.app.updates.skippedVersion = nil   // "Clear" writes null
        XCTAssertEqual(ConfigDocument(config: c).json["app"]?["updates"]?["skipped_version"], .null)
        // a P1–P4 document without app.updates decodes to the defaults without issues
        let old = try ConfigDocument(parsing: Data(#"{"app":{"log_level":"warn"}}"#.utf8))
        XCTAssertEqual(old.issues, [])
        XCTAssertEqual(old.config.app.updates, NemoConfig.Updates())
        XCTAssertEqual(old.json["app"]?["updates"]?["channel"], "main", "and the defaults are written back")
        // wrong types keep the defaults and name the key
        let bad = try ConfigDocument(parsing: Data(#"{"app":{"updates":{"check":"hourly","channel":5,"auto_download":"yes","skipped_version":7}}}"#.utf8))
        XCTAssertEqual(bad.config.app.updates, NemoConfig.Updates())
        XCTAssertEqual(Set(bad.issues.map { String($0.split(separator: ":")[0]) }),
                       ["app.updates.check", "app.updates.channel", "app.updates.auto_download", "app.updates.skipped_version"])
        let notObject = try ConfigDocument(parsing: Data(#"{"app":{"updates":"weekly"}}"#.utf8))
        XCTAssertEqual(notObject.issues, ["app.updates: must be an object"])
        // validation
        func issues(_ f: (inout NemoConfig) -> Void) -> [ValidationIssue] {
            var x = NemoConfig()
            f(&x)
            return Validator.validate(x, context: ValidationContext()).filter { $0.key.hasPrefix("app.updates") }
        }
        XCTAssertEqual(issues { _ in }, [])
        XCTAssertEqual(issues { $0.app.updates.skippedVersion = "v0.2.0" }, [])
        XCTAssertEqual(issues { $0.app.updates.skippedVersion = String(repeating: "a", count: 128) }, [])
        for bad in ["", "has space", String(repeating: "a", count: 129), "tab\there", "é"] {
            let i = issues { $0.app.updates.skippedVersion = bad }
            XCTAssertEqual(i.map(\.key), ["app.updates.skipped_version"], bad)
            XCTAssertEqual(i.first?.severity, .error)
            XCTAssertEqual(i.first?.fix, "Clear")
        }
        let ad = issues { $0.app.updates.autoDownload = true }
        XCTAssertEqual(ad.map(\.severity), [.warning], "auto_download is accepted but unused in v1")
        // the server validates and keeps the same keys (src/server/config.cpp)
        let src = try Repo.text("src/server/config.cpp")
        for k in ["check", "channel", "auto_download", "skipped_version"] {
            XCTAssertTrue(src.contains(#"d.field(up, "app.updates", "\#(k)""#), "server lacks app.updates.\(k)")
        }
        XCTAssertTrue(src.contains(#"one_of({"off", "launch", "daily"}"#) && src.contains(#"one_of({"releases", "main"}"#))
    }

    func testUnknownKeysArePreserved() throws {
        let original = """
        { "version": 1,
          "zeta_top": {"keep": [1, 2.5, "x"]},
          "network": { "port": 6400, "future_net": true },
          "model": { "ctx": 32768, "custom": {"a": null}, "advanced": { "io_threads": 2, "new_knob": "v" } },
          "app": { "updates": { "check": "launch", "channel": "main", "auto_download": false, "skipped_version": null },
                   "log_level": "debug" },
          "tools": { "enabled": false, "allow": ["read_file"] } }
        """
        var doc = try ConfigDocument(parsing: Data(original.utf8))
        XCTAssertEqual(doc.issues, [])
        XCTAssertEqual(doc.config.network.port, 6400)
        XCTAssertEqual(doc.config.model.ctx, 32768)
        XCTAssertEqual(doc.config.model.advanced.ioThreads, 2)
        XCTAssertEqual(doc.config.app.logLevel, .debug)
        XCTAssertFalse(doc.config.tools.enabled)
        doc.config.network.port = 6500
        doc.config.model.advanced.ioThreads = 8
        let out = doc.json
        XCTAssertEqual(out["zeta_top"], ["keep": [1, 2.5, "x"]])
        XCTAssertEqual(out["network"]?["future_net"], true)
        XCTAssertEqual(out["network"]?["port"], 6500)
        XCTAssertEqual(out["model"]?["custom"], ["a": nil])
        XCTAssertEqual(out["model"]?["advanced"]?["new_knob"], "v")
        XCTAssertEqual(out["model"]?["advanced"]?["io_threads"], 8)
        XCTAssertEqual(out["app"]?["updates"]?["channel"], "main")
        XCTAssertEqual(out["tools"]?["allow"], ["read_file"])
        // original key order first, new keys appended
        XCTAssertEqual(Array(out.objectValue!.keys.prefix(6)), ["version", "zeta_top", "network", "model", "app", "tools"])
        XCTAssertEqual(out["network"]?.objectValue?.keys.first, "port")
        // and it survives a write → read cycle
        let again = try ConfigDocument(parsing: Data(doc.serialized().utf8))
        XCTAssertEqual(again.json, out)
    }

    func testWrongTypesFallBackWithIssues() throws {
        let text = #"{"network":{"port":"6366","host":5},"model":{"ctx":1.5,"arena_mb":"big","spec":"turbo"},"gen":{"seed":"x"},"idle":7}"#
        let doc = try ConfigDocument(parsing: Data(text.utf8))
        XCTAssertEqual(doc.config.network.port, 6366)
        XCTAssertEqual(doc.config.model.ctx, 1_048_576)
        XCTAssertEqual(doc.config.model.arenaMB, .autoMax)
        XCTAssertEqual(doc.config.model.spec, .off)
        XCTAssertEqual(Set(doc.issues.map { String($0.split(separator: ":")[0]) }),
                       ["network.port", "network.host", "model.ctx", "model.arena_mb", "model.spec", "gen.seed", "idle"])
    }

    func testMigrationAndVersion() throws {
        let doc = try ConfigDocument(parsing: Data(#"{"model":{"ctx":8192}}"#.utf8))
        XCTAssertEqual(doc.json["version"], 1)
        XCTAssertEqual(doc.config.model.ctx, 8192)
        let newer = try ConfigDocument(parsing: Data(#"{"version":2,"model":{"ctx":8192}}"#.utf8))
        XCTAssertEqual(newer.raw["version"], 2, "a newer document's version is kept in the raw tree")
        XCTAssertThrowsError(try ConfigDocument(parsing: Data("[1,2]".utf8)))
        XCTAssertThrowsError(try ConfigDocument(parsing: Data("{".utf8)))
    }

    func testCodableBridge() throws {
        var c = NemoConfig()
        c.model.arenaMB = .mb(20480)
        c.reasoning.default = .max
        let data = try JSONEncoder().encode(c)
        let back = try JSONDecoder().decode(NemoConfig.self, from: data)
        XCTAssertEqual(back, c)
    }

    func testStoreWritesAtomicallyAndReads() throws {
        let dir = try tempDir()
        let store = ConfigStore(url: dir.appendingPathComponent("sub/config.json"))
        XCTAssertEqual(try store.load().config, NemoConfig(), "missing file → defaults")
        var doc = try store.load()
        doc.config.idle.minutes = 30
        try store.save(doc)
        let back = try store.load()
        XCTAssertEqual(back.config.idle.minutes, 30)
        let raw = try String(contentsOf: store.url, encoding: .utf8)
        XCTAssertTrue(raw.hasPrefix("{\n  \"version\": 1,"))
        XCTAssertFalse(raw.contains("api_key\""), "no secret key field in the file")
    }

    func testJSONValueParserEdgeCases() throws {
        let v = try JSONValue.parse(#"{"a":"\u00e9\ud83d\ude00\n","b":-1.5e3,"c":[true,false,null],"d":9007199254740993}"#)
        XCTAssertEqual(v["a"], "é😀\n")
        XCTAssertEqual(v["b"]?.doubleValue, -1500)
        XCTAssertEqual(v["c"], [true, false, nil])
        XCTAssertEqual(v["d"], .int(9_007_199_254_740_993))
        XCTAssertEqual(try JSONValue.parse(v.serialized(pretty: false)), v)
        XCTAssertEqual(try JSONValue.parse(v.serialized(pretty: true)), v)
        XCTAssertThrowsError(try JSONValue.parse(#"{"a":1,}"#))
        XCTAssertThrowsError(try JSONValue.parse("01x"))
        XCTAssertThrowsError(try JSONValue.parse(#""\x""#))
        XCTAssertEqual(JSONValue.format(0.005), "0.005")
        XCTAssertEqual(JSONValue.format(60), "60.0")
    }

    func testExpandTilde() {
        XCTAssertEqual(expandTilde("~/nemo-engine/weights", home: "/Users/x"), "/Users/x/nemo-engine/weights")
        XCTAssertEqual(expandTilde("~", home: "/Users/x"), "/Users/x")
        XCTAssertEqual(expandTilde("/abs/~/p", home: "/Users/x"), "/abs/~/p")
        XCTAssertEqual(expandTilde("~other/p", home: "/Users/x"), "~other/p")
    }

    func testRestorePercentageRoundTrip() throws {
        let old = try ConfigDocument(parsing: Data(#"{"model":{"advanced":{}}}"#.utf8))
        XCTAssertEqual(old.config.model.advanced.arenaRestorePct, 50)
        var c = NemoConfig()
        XCTAssertEqual(c.model.advanced.arenaRestorePct, 50)
        for pct in [0, 25, 50, 100] {
            c.model.advanced.arenaRestorePct = pct
            let back = try ConfigDocument(parsing: Data(ConfigDocument(config: c).serialized().utf8))
            XCTAssertEqual(back.issues, [])
            XCTAssertEqual(back.json["model"]?["advanced"]?["arena_restore_pct"]?.intValue, Int64(pct))
            XCTAssertEqual(back.config, c)
        }
    }

    /// perf2-prefetch-budget: the prefill prefetch-selection keys — defaults = the server's previous behaviour
    /// (demote on, the rest off), round trip, wrong types keep the default, and the server parser knows each key.
    func testPrefetchSelectionKeysRoundTrip() throws {
        let d = NemoConfig().model.advanced
        XCTAssertEqual([d.prefetchVote, d.prefetchVoteMinN, d.prefetchTopB, d.prefetchBudget], [0, 16, 0, 0])
        XCTAssertFalse(d.prefetchFirstMoe)
        XCTAssertTrue(d.demoteUnusedPrefetch)
        XCTAssertFalse(d.mtpAppendKvOnly)
        XCTAssertEqual(d.prefillBlock, 1024)
        XCTAssertEqual(d.mmaExperts, 16)
        XCTAssertFalse(d.mmaExpertsXs)
        XCTAssertEqual(d.mmaDenseSmall, 0)
        XCTAssertEqual(d.mmaDense, 16)
        XCTAssertEqual(NemoConfig().model.spec, .off)
        var c = NemoConfig()
        c.model.advanced.prefetchVote = 3
        c.model.advanced.prefetchVoteMinN = 32
        c.model.advanced.prefetchTopB = 64
        c.model.advanced.prefetchBudget = 48
        c.model.advanced.prefetchFirstMoe = true
        c.model.advanced.demoteUnusedPrefetch = false
        c.model.advanced.mtpAppendKvOnly = true
        c.model.advanced.prefillBlock = 2048
        c.model.advanced.mmaExperts = 0
        c.model.advanced.mmaExpertsXs = true
        c.model.advanced.mmaDenseSmall = 6
        let text = ConfigDocument(config: c).serialized()
        let back = try ConfigDocument(parsing: Data(text.utf8))
        XCTAssertEqual(back.issues, [])
        XCTAssertEqual(back.config, c)
        let a = back.json["model"]?["advanced"]
        XCTAssertEqual(a?["prefetch_budget"], 48)
        XCTAssertEqual(a?["demote_unused_prefetch"], false)
        XCTAssertEqual(a?["mtp_append_kv_only"], true)
        XCTAssertEqual(a?["prefill_block"], 2048)
        XCTAssertEqual(a?["mma_experts"], 0)
        XCTAssertEqual(a?["mma_experts_xs"], true)
        XCTAssertEqual(a?["mma_dense_small"], 6)
        // an older document without the keys decodes to the defaults
        let old = try ConfigDocument(parsing: Data(#"{"model":{"advanced":{"io_threads":2}}}"#.utf8))
        XCTAssertEqual(old.issues, [])
        XCTAssertEqual(old.config.model.advanced.prefetchBudget, 0)
        XCTAssertEqual(old.config.model.advanced.mmaDenseSmall, 0)
        XCTAssertTrue(old.config.model.advanced.demoteUnusedPrefetch)
        let bad = try ConfigDocument(parsing: Data(#"{"model":{"advanced":{"prefetch_budget":"64","demote_unused_prefetch":"off"}}}"#.utf8))
        XCTAssertEqual(bad.config.model.advanced.prefetchBudget, 0)
        XCTAssertTrue(bad.config.model.advanced.demoteUnusedPrefetch)
        XCTAssertEqual(Set(bad.issues.map { String($0.split(separator: ":")[0]) }),
                       ["model.advanced.prefetch_budget", "model.advanced.demote_unused_prefetch"])
        let src = try Repo.text("src/server/config.cpp")
        for k in ["prefetch_vote", "prefetch_vote_min_n", "prefetch_top_b", "prefetch_budget", "prefetch_first_moe",
                  "demote_unused_prefetch", "mtp_append_kv_only", "prefill_block",
                  "mma_experts", "mma_experts_xs", "mma_dense_small"] {
            XCTAssertTrue(src.contains(#"d.field(adv, "model.advanced", "\#(k)""#), k)
        }
    }
}
