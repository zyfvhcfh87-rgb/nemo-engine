import XCTest

@testable import NemoKit

final class ValidationTests: XCTestCase {
    /// A context where the weights folder is complete (presence only; synthetic paths).
    func ctx(files: Set<String> = Set(WeightsCheck.requiredFiles.map { "/w/" + $0 }), dirs: Set<String> = ["/w"],
             ram: Int64 = MemoryConstants.referenceRAM, portFree: Bool? = nil, key: Bool = false,
             exec: Set<String> = []) -> ValidationContext {
        ValidationContext(
            ramBytes: ram, home: "/Users/t", fileExists: { files.contains($0) || dirs.contains($0) },
            isDirectory: { dirs.contains($0) }, isExecutable: { exec.contains($0) },
            portIsFree: portFree.map { f in { @Sendable _, _ in f } }, apiKeyPresent: key)
    }

    func base() -> NemoConfig {
        var c = NemoConfig()
        c.model.weightsDir = "/w"
        return c
    }

    func keys(_ i: [ValidationIssue], _ s: ValidationIssue.Severity = .error) -> Set<String> {
        Set(i.filter { $0.severity == s }.map(\.key))
    }

    func testDefaultsAreValid() {
        let i = Validator.validate(base(), context: ctx())
        XCTAssertEqual(i, [], "\(i)")
    }

    func testSmallBatchDenseThreshold() {
        var c = base()
        c.model.spec = .auto
        c.model.advanced.mmaExperts = 5
        for n in [-1, 0, 1, 6, 16, 17] {
            c.model.advanced.mmaDenseSmall = n
            let errors = keys(Validator.validate(c, context: ctx()))
            XCTAssertEqual(errors.contains("model.advanced.mma_dense_small"), !(0...16).contains(n))
        }
    }

    func testRestorePercentage() {
        var c = base()
        for pct in [-1, 0, 25, 100, 101] {
            c.model.advanced.arenaRestorePct = pct
            let errors = keys(Validator.validate(c, context: ctx()))
            XCTAssertEqual(errors.contains("model.advanced.arena_restore_pct"), !(0...100).contains(pct))
        }
    }

    func testPort() {
        var c = base()
        c.network.port = 80
        XCTAssertEqual(keys(Validator.validate(c, context: ctx())), ["network.port"])
        c.network.port = 70000
        XCTAssertEqual(keys(Validator.validate(c, context: ctx())), ["network.port"])
        c.network.port = 6366
        let busy = Validator.validate(c, context: ctx(portFree: false))
        XCTAssertEqual(keys(busy), ["network.port"])
        XCTAssertEqual(busy.first?.fix, "Use next free port")
        XCTAssertEqual(Validator.validate(c, context: ctx(portFree: true)), [])
    }

    func testLANBindNeedsAnAPIKey() {
        var c = base()
        c.network.host = "0.0.0.0"
        let i = Validator.validate(c, context: ctx())
        XCTAssertEqual(keys(i), ["network.host"])
        XCTAssertTrue(i[0].message.contains("API key"))
        c.network.apiKeyEnabled = true
        XCTAssertEqual(keys(Validator.validate(c, context: ctx(key: false))), ["network.host", "network.api_key_enabled"])
        XCTAssertEqual(keys(Validator.validate(c, context: ctx(key: true))), [])
        c.network.host = "localhost"
        c.network.apiKeyEnabled = false
        XCTAssertEqual(Validator.validate(c, context: ctx()), [])
    }

    func testWeightsFolderPresence() {
        var c = base()
        let partial = ctx(files: ["/w/dense.bin", "/w/params.json", "/w/tekken.json"])
        let i = Validator.validate(c, context: partial)
        XCTAssertEqual(keys(i), ["model.weights_dir"])
        XCTAssertTrue(i[0].message.contains("experts.bin") && i[0].message.contains("manifest.json"), i[0].message)
        XCTAssertFalse(i[0].message.contains("dense.bin"))
        c.model.weightsDir = "/nope"
        XCTAssertTrue(Validator.validate(c, context: ctx())[0].message.contains("not found"))
        c.model.weightsDir = ""
        XCTAssertEqual(keys(Validator.validate(c, context: ctx())), ["model.weights_dir"])
        XCTAssertEqual(WeightsCheck.requiredFiles, ["dense.bin", "experts.bin", "manifest.json", "params.json", "tekken.json"])
    }

    func testWeightsFolderOnDisk() throws {
        let d = try tempDir()
        for f in WeightsCheck.requiredFiles.dropLast() { FileManager.default.createFile(atPath: d.appendingPathComponent(f).path, contents: Data()) }
        XCTAssertEqual(WeightsCheck.missing(in: d.path, fileExists: { FileManager.default.fileExists(atPath: $0) }), ["tekken.json"])
        var c = NemoConfig()
        c.model.weightsDir = d.path
        XCTAssertEqual(keys(Validator.validate(c, context: ValidationContext(ramBytes: MemoryConstants.referenceRAM))), ["model.weights_dir"])
        FileManager.default.createFile(atPath: d.appendingPathComponent("tekken.json").path, contents: Data())
        XCTAssertEqual(Validator.validate(c, context: ValidationContext(ramBytes: MemoryConstants.referenceRAM)), [])
    }

    func testContextAndArenaRanges() {
        var c = base()
        c.model.ctx = 1024
        XCTAssertEqual(keys(Validator.validate(c, context: ctx())), ["model.ctx"])
        c.model.ctx = 1_048_577
        XCTAssertEqual(keys(Validator.validate(c, context: ctx())), ["model.ctx"])
        c.model.ctx = 2048
        XCTAssertEqual(keys(Validator.validate(c, context: ctx())), [])
        c.model.arenaMB = .mb(4096)
        XCTAssertEqual(keys(Validator.validate(c, context: ctx())), ["model.arena_mb"])
        // perf-arena-automax: manual arenas go up to 38 912 MiB (one MTLBuffer; Metal's limit is 38.88 GiB)
        c.model.arenaMB = .mb(30000)
        XCTAssertEqual(keys(Validator.validate(c, context: ctx())), [])
        c.model.arenaMB = .mb(38912)
        XCTAssertEqual(keys(Validator.validate(c, context: ctx())), [])
        c.model.arenaMB = .mb(38913)
        let over = Validator.validate(c, context: ctx())
        XCTAssertEqual(keys(over), ["model.arena_mb"])
        XCTAssertTrue(over[0].message.contains("38.88 GiB"), over[0].message)
        c.model.arenaMB = .autoMax
        XCTAssertEqual(keys(Validator.validate(c, context: ctx())), [])
        c.model.arenaMB = .mb(24576)
        XCTAssertEqual(keys(Validator.validate(c, context: ctx())), [])
    }

    /// perf-arena-automax: memory target / reserve ranges, and the Metal working-set hint only when exceeded.
    func testAutoMaxKnobsAndCeilingHint() {
        var c = base()
        c.model.arenaMB = .autoMax
        c.model.memoryTargetGB = 4
        c.model.memoryReserveGB = 2
        XCTAssertEqual(keys(Validator.validate(c, context: ctx())), ["model.memory_target_gb", "model.memory_reserve_gb"])
        c.model.memoryTargetGB = 48
        c.model.memoryReserveGB = 8
        XCTAssertEqual(Validator.validate(c, context: ctx()), [], "auto-max 38 GiB @ 1M on 64 GB stays under the 51.84 GiB ceiling")
        // a 48 GB Mac (ceiling 0.81 × 48 = 38.9 GiB): auto-max's 38 GiB request + caches + staging exceeds it
        let small = Validator.validate(c, context: ctx(ram: 48 << 30))
        XCTAssertEqual(keys(small, .warning), ["model.arena_mb"])
        XCTAssertTrue(small[0].message.contains("iogpu.wired_limit_mb=49152"), small[0].message)
        XCTAssertEqual(keys(small), [], "a warning, never a blocker")
        // CPU backend: no Metal ceiling
        c.model.backend = .cpu
        XCTAssertEqual(keys(Validator.validate(c, context: ctx(ram: 48 << 30)), .warning), [])
    }

    func testPlannedMemoryWarnings() {
        var c = base()
        // manual 24 GiB arena at 1M on 64 GB with bf16 dense: 14.8 + 24 + 5.2 + 0.06 = 44.0 GiB = 68.8 % → red (warning)
        c.model.arenaMB = .mb(24576)
        c.model.dense = .bf16
        let i = Validator.validate(c, context: ctx())
        XCTAssertEqual(keys(i, .warning), ["model.arena_mb"])
        XCTAssertTrue(i[0].message.contains("60 %"), i[0].message)
        XCTAssertEqual(keys(i), [], "a warning, not a blocker (the engine still clamps)")
        // int8 dense (the default) reads ~4.8 GB, not dense.bin's 12.7 GiB: 4.5 + 24 + 5.2 + 0.06 = 33.7 GiB = 52.6 % → fine
        c.model.dense = .int8
        XCTAssertEqual(Validator.validate(c, context: ctx()), [])
        // auto at 1M on 64 GB = 24 GiB (int8 dense): fine. 48 GB → 18 GiB, still fine; 40 GB drops below 16 GiB → amber
        c.model.arenaMB = .auto
        XCTAssertEqual(Validator.validate(c, context: ctx()), [])
        XCTAssertEqual(Validator.validate(c, context: ctx(ram: 48 << 30)), [])
        let small = Validator.validate(c, context: ctx(ram: 40 << 30))
        XCTAssertEqual(keys(small, .warning), ["model.ctx"])
    }

    func testSamplingAndMisc() {
        var c = base()
        c.gen.temperature = 2.5
        c.gen.topP = 0
        c.gen.minP = 1
        c.gen.seed = -1
        c.gen.stop = Array(repeating: "x", count: 9)
        c.gen.maxTokensDefault = 0
        c.idle.minutes = 721
        c.model.chunk = 8
        c.model.slots = 3
        c.network.queueDepth = 17
        c.network.maxBodyMB = 0
        c.app.logRetentionDays = 0
        XCTAssertEqual(keys(Validator.validate(c, context: ctx())),
                       ["gen.temperature", "gen.top_p", "gen.min_p", "gen.seed", "gen.stop", "gen.max_tokens_default",
                        "idle.minutes", "model.chunk", "model.slots", "network.queue_depth", "network.max_body_mb",
                        "app.log_retention_days"])
        var d = base()
        d.gen.maxTokensDefault = 4096
        d.model.ctx = 2048
        XCTAssertEqual(keys(Validator.validate(d, context: ctx()), .warning), ["gen.max_tokens_default"])
        d.model.spec = .lookup
        XCTAssertTrue(keys(Validator.validate(d, context: ctx()), .warning).contains("model.spec"))
        d.model.spec = .mtp
        XCTAssertTrue(keys(Validator.validate(d, context: ctx()), .warning).contains("model.spec"))
        d.model.spec = .auto   // auto keeps the prompt cache (prefix reuse): no warning
        XCTAssertFalse(keys(Validator.validate(d, context: ctx()), .warning).contains("model.spec"))
    }

    /// P4 `model.slots`: 1 or 2; 2 only up to a 256K context (design §5.4.9); KV + GDP reserved per slot.
    func testSlots() {
        var c = base()
        c.model.ctx = 262_144
        c.model.slots = 2
        XCTAssertEqual(keys(Validator.validate(c, context: ctx())), [], "2 slots at 256K are fine")
        c.model.ctx = 524_288
        let big = Validator.validate(c, context: ctx())
        XCTAssertEqual(keys(big), ["model.slots"])
        XCTAssertEqual(big.first?.fix, "Use 1 slot")
        XCTAssertTrue(big.first?.message.contains("256K") == true)
        c.model.slots = 0
        XCTAssertEqual(Validator.validate(c, context: ctx()).first { $0.key == "model.slots" }?.message, "Slots must be 1 or 2")
        c.model.slots = 1
        c.model.ctx = 1_048_576
        XCTAssertEqual(keys(Validator.validate(c, context: ctx())), [])
        let e = MemoryEstimator.reference
        let one = e.estimate(ctx: 262_144, arena: .auto)
        let two = e.estimate(ctx: 262_144, arena: .auto, slots: 2)
        XCTAssertEqual(two.kvReservedBytes, 2 * one.kvReservedBytes)
        XCTAssertEqual(two.gdpBytes, 2 * one.gdpBytes)
        // the auto arena subtracts one window per slot, like the engine's auto_arena_bytes (planned caches × slots)
        XCTAssertEqual(two.arenaMB, e.autoArenaMB(ctx: 262_144, slots: 2))
        XCTAssertLessThanOrEqual(two.arenaMB, one.arenaMB)
        XCTAssertEqual(two.plannedSetBytes - one.plannedSetBytes,
                       one.kvReservedBytes + one.gdpBytes + (two.arenaBytes - one.arenaBytes))
        XCTAssertEqual(two.slots, 2)
        XCTAssertEqual(e.presetTable(slots: 2)[3].estimate.kvReservedBytes, two.kvReservedBytes)
    }

    func testAdvancedPaths() {
        var c = base()
        c.app.enginePath = "~/bin/nemo"
        XCTAssertEqual(keys(Validator.validate(c, context: ctx())), ["app.engine_path"])
        XCTAssertEqual(keys(Validator.validate(c, context: ctx(exec: ["/Users/t/bin/nemo"]))), [])
        c.app.enginePath = ""
        c.model.advanced.kernelsDir = "/k"
        XCTAssertEqual(keys(Validator.validate(c, context: ctx())), ["model.advanced.kernels_dir"])
        XCTAssertEqual(keys(Validator.validate(c, context: ctx(dirs: ["/w", "/k/kernels"]))), [])
        c.model.advanced.kernelsDir = ""
        c.model.advanced.lookupNgram = 1
        c.model.advanced.lookupMinNgram = 2
        c.model.advanced.prefetchDepth = 3
        XCTAssertEqual(keys(Validator.validate(c, context: ctx())), ["model.advanced.lookup_ngram", "model.advanced.prefetch_depth"])
    }

    func testPortProbeAndLsofParse() throws {
        // bind an ephemeral port and check the probe sees it busy
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        defer { close(fd) }
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = 0
        inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr)
        _ = withUnsafePointer(to: &addr) { $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { Darwin.bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) } }
        Darwin.listen(fd, 1)
        var len = socklen_t(MemoryLayout<sockaddr_in>.size)
        _ = withUnsafeMutablePointer(to: &addr) { $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { getsockname(fd, $0, &len) } }
        let port = Int(UInt16(bigEndian: addr.sin_port))
        XCTAssertFalse(PortProbe.isFree(port: port))
        XCTAssertEqual(PortProbe.nextFree(after: 6366, isFree: { _, p in p == 6369 }), 6369)
        XCTAssertEqual(PortProbe.nextFree(after: 65535, isFree: { _, p in p == 1024 }), 1024)
        XCTAssertEqual(PortProbe.parseLsof("COMMAND   PID USER   FD   TYPE DEVICE SIZE/OFF NODE NAME\nnemo    4242 razvan 5u IPv4 0x1 0t0 TCP 127.0.0.1:6366 (LISTEN)\n"),
                       "nemo (pid 4242, user razvan)")
        XCTAssertNil(PortProbe.parseLsof(""))
        let owner = PortProbe.owner(port: port)
        XCTAssertNotNil(owner, "lsof finds this test process as the listener")
    }

    /// perf2-prefetch-budget: the prefetch-selection ranges match the server (vote / top-B / budget 0–512, min-n ≥ 1).
    func testPrefetchSelectionRanges() {
        var c = base()
        c.model.advanced.prefetchVote = 513
        c.model.advanced.prefetchVoteMinN = 0
        c.model.advanced.prefetchTopB = -1
        c.model.advanced.prefetchBudget = 513
        XCTAssertEqual(keys(Validator.validate(c, context: ctx())),
                       ["model.advanced.prefetch_vote", "model.advanced.prefetch_vote_min_n", "model.advanced.prefetch_top_b",
                        "model.advanced.prefetch_budget"])
        c.model.advanced.prefetchVote = 512
        c.model.advanced.prefetchVoteMinN = 1
        c.model.advanced.prefetchTopB = 0
        c.model.advanced.prefetchBudget = 512
        XCTAssertEqual(Validator.validate(c, context: ctx()), [])
    }
}
