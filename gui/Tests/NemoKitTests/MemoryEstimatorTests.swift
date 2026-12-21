import XCTest

@testable import NemoKit

/// The design §4 table, row by row (64 GB Mac).
final class MemoryEstimatorTests: XCTestCase {
    struct Row {
        let label: String
        let kvGiB: String       // "KV caches reserved", 2 decimals
        let autoArenaGiB: Int
        let plannedGiB: String  // "Planned set", 1 decimal
        let prefill: Double     // cold prefill of a full window, seconds (table: ~25 s … ~55 min)
    }

    // Defaults: int8 dense + int8 head, spec off (no MTP caches), chunk 64. perf2-budget-exact: the auto rule counts
    // the GPU-read dense set (≈ 4.5–4.8 GB, not the 12.7 GiB dense.bin), so it reaches the 24 GiB cap at every preset.
    let table: [Row] = [
        Row(label: "8K", kvGiB: "0.04", autoArenaGiB: 24, plannedGiB: "28.6", prefill: 25),
        Row(label: "32K", kvGiB: "0.16", autoArenaGiB: 24, plannedGiB: "28.7", prefill: 1.7 * 60),
        Row(label: "128K", kvGiB: "0.64", autoArenaGiB: 24, plannedGiB: "29.2", prefill: 7 * 60),
        Row(label: "256K", kvGiB: "1.29", autoArenaGiB: 24, plannedGiB: "29.8", prefill: 14 * 60),
        Row(label: "512K", kvGiB: "2.58", autoArenaGiB: 24, plannedGiB: "31.1", prefill: 27 * 60),
        Row(label: "1M", kvGiB: "5.16", autoArenaGiB: 24, plannedGiB: "33.7", prefill: 55 * 60),
    ]

    func testPresetTableMatchesDesign() {
        let rows = MemoryEstimator.reference.presetTable()
        XCTAssertEqual(rows.map(\.preset.label), table.map(\.label))
        for (r, want) in zip(rows, table) {
            let e = r.estimate
            XCTAssertEqual(String(format: "%.2f", MemoryEstimate.gib(e.kvReservedBytes)), want.kvGiB, want.label)
            XCTAssertEqual(e.arenaMB, want.autoArenaGiB * 1024, want.label)
            XCTAssertTrue(e.arenaIsAuto)
            XCTAssertEqual(String(format: "%.1f", MemoryEstimate.gib(e.plannedSetBytes)), want.plannedGiB, want.label)
            XCTAssertEqual(e.coldPrefillSeconds, want.prefill, accuracy: want.prefill * 0.06, want.label)
            XCTAssertEqual(e.level, .ok, want.label)
            XCTAssertLessThan(e.plannedFraction, 0.60, want.label)
        }
        // the percentages quoted in §4 / §10.1
        XCTAssertEqual(String(format: "%.1f", rows[0].estimate.plannedFraction * 100), "44.6")
        XCTAssertEqual(String(format: "%.1f", rows[5].estimate.plannedFraction * 100), "52.6")
    }

    func testConstantsMatchTheEngine() throws {
        XCTAssertEqual(MemoryConstants.kvIdxBytesPerToken, 5280)
        XCTAssertEqual(MemoryConstants.mtpBytesPerToken, 660)
        XCTAssertEqual(MemoryConstants.kvBytesPerToken, 5940)
        XCTAssertEqual(MemoryConstants.gdpSlotBytes, 32 * 989_184)
        // the engine owns the rule now (resolved at load on measured numbers); the GUI mirrors its source
        let src = try Repo.text("src/core/model.cpp")
        XCTAssertTrue(src.contains("0.60 * double(ram_bytes) - double(dense_bytes) - double(planned_bytes) - double(staging_bytes)"),
                      "auto_arena_bytes rule changed")
        XCTAssertTrue(src.contains("a = std::max(8.0, std::min(24.0, a));"), "auto_arena_bytes clamp changed")
        XCTAssertTrue(src.contains("if (!ram_bytes) return kArenaLegacyMaxBytes;"), "auto_arena_bytes unknown-RAM rule changed")
        XCTAssertTrue(src.contains("b.shared = 2 * D + 2 * pow2_cap(std::max(D, b.readout), 4 * kMiB);"), "staging shared term changed")
        XCTAssertTrue(src.contains("b.margin = 32 * kMiB;"), "staging margin changed")
        XCTAssertTrue(src.contains("s.gdp_row = 24 * 128 + 24 * 3 * 128 + 24 * 3 * 64 + 24 * 3 + 24 + 24 * 64;"),
                      "released GDP scratch row changed")
        XCTAssertFalse(try Repo.text("src/server/config.cpp").contains("dense.bin"), "the server no longer sizes auto from dense.bin")
        // /admin/status example in §5.3: kv_reserved at 128K with spec on (KV + indexer + MTP rows)
        XCTAssertEqual(MemoryEstimator.reference.kvReserved(ctx: 131_072, spec: .auto), 778_567_680)
        XCTAssertEqual(MemoryEstimator.reference.kvReserved(ctx: 131_072), 692_060_160)
    }

    /// The same bytes tests/test_serve.cpp asserts for the engine's prefill_staging_bound(released_staging_shape).
    func testStagingMirrorsTheEngine() {
        XCTAssertEqual(StagingBound.bytes(chunk: 64, ctx: 1_048_576), 378_724_352)   // 0.353 GiB (was 2 GiB)
        XCTAssertEqual(StagingBound.bytes(chunk: 64, ctx: 524_288), 378_724_352)     // was 1 GiB
        XCTAssertEqual(StagingBound.bytes(chunk: 64, ctx: 262_144), 378_724_352)
        XCTAssertEqual(StagingBound.bytes(chunk: 64, ctx: 131_072), 328_392_704)
        XCTAssertEqual(StagingBound.bytes(chunk: 128, ctx: 1_048_576), 554_483_712)  // was 4 GiB
        XCTAssertEqual(StagingBound.bytes(chunk: 256, ctx: 1_048_576), 906_002_432)  // was 8 GiB
        XCTAssertGreaterThan(StagingBound.bytes(chunk: 64, ctx: 32768), 8 * 64 * 32768 * 4)   // the old rule under-counted
        XCTAssertLessThan(StagingBound.bytes(chunk: 64, ctx: 1_048_576, logitsRows: 1), StagingBound.bytes(chunk: 64, ctx: 1_048_576))
        XCTAssertEqual(StagingBound.bytes(chunk: 0, ctx: 1_048_576), 0)
        // block prefill (model.advanced.prefill_block)
        XCTAssertEqual(StagingBound.bytes(chunk: 64, ctx: 1_048_576, block: 127), 378_724_352)
        XCTAssertEqual(StagingBound.bytes(chunk: 64, ctx: 1_048_576, block: 512), 495_197_184)
        XCTAssertEqual(StagingBound.bytes(chunk: 64, ctx: 1_048_576, block: 2048), 645_716_992)
        XCTAssertEqual(StagingBound.bytes(chunk: 64, ctx: 1_048_576, block: 4096), 846_404_608)
    }

    func testAutoArenaRule() {
        let e = MemoryEstimator.reference
        XCTAssertEqual(e.autoArenaMB(ctx: 2048), 24576)
        // int8 (default): 24 GiB through 1M (the old dense.bin rule gave 22 at 512K and 19 at 1M)
        XCTAssertEqual(e.autoArenaMB(ctx: 524_288), 24 * 1024)
        XCTAssertEqual(e.autoArenaMB(ctx: 1_048_576), 24 * 1024)
        XCTAssertEqual(e.autoArenaMB(ctx: 1_048_576, spec: .auto), 24 * 1024)
        // 2 slots subtract two windows: 1M → 23 GiB (spec off), 21 (spec auto: MTP rows + prefix bank)
        XCTAssertEqual(e.autoArenaMB(ctx: 1_048_576, slots: 2), 23 * 1024)
        XCTAssertEqual(e.autoArenaMB(ctx: 1_048_576, slots: 2, spec: .auto), 21 * 1024)
        XCTAssertEqual(e.autoArenaMB(ctx: 2048, slots: 2), 24576)
        // prefix checkpoints (spec off) are planned: 2 slots × 8 × 31.65 MB = 0.47 GiB
        XCTAssertEqual(e.autoArenaMB(ctx: 1_048_576, slots: 2, checkpoints: 8), 22 * 1024)
        XCTAssertEqual(e.autoArenaMB(ctx: 1_048_576, slots: 2, spec: .auto, checkpoints: 8), 21 * 1024)   // ignored with spec on
        // bf16 dense maps dense.bin + FP8 copies + the head for the GPU (14.8 GiB): 20 / 18 GiB at 512K / 1M
        XCTAssertEqual(e.autoArenaMB(ctx: 524_288, dense: .bf16), 20 * 1024)
        XCTAssertEqual(e.autoArenaMB(ctx: 1_048_576, dense: .bf16), 18 * 1024)
        // small machines: 32 GB → 9 GiB at 1M, 13 GiB at 128K (amber below 16 GiB); 24 GB → the 8 GiB floor
        let small = MemoryEstimator(ramBytes: 32 << 30)
        XCTAssertEqual(small.autoArenaMB(ctx: 1_048_576), 9 * 1024)
        XCTAssertEqual(small.estimate(ctx: 1_048_576, arena: .auto).level, .amber)
        XCTAssertEqual(small.estimate(ctx: 131_072, arena: .auto).level, .amber)
        XCTAssertEqual(MemoryEstimator(ramBytes: 24 << 30).autoArenaMB(ctx: 131_072), 8192)
        // 48 GB: 23 GiB at 128K now (int8 dense) → no amber
        XCTAssertEqual(MemoryEstimator(ramBytes: 48 << 30).estimate(ctx: 131_072, arena: .auto).level, .ok)
    }

    func testManualArenaGuard() {
        let e = MemoryEstimator.reference
        XCTAssertEqual(e.estimate(ctx: 8192, arena: .mb(24576)).level, .ok)
        XCTAssertEqual(e.estimate(ctx: 1_048_576, arena: .mb(24576)).level, .ok)   // int8: 33.7 GiB = 52.6 %
        let over = e.estimate(ctx: 1_048_576, arena: .mb(24576), dense: .bf16)   // 44.0 GiB = 68.8 %
        XCTAssertEqual(over.level, .red)
        XCTAssertGreaterThan(over.plannedFraction, 0.60)
    }

    /// perf-arena-automax: dense by quant, staging, auto-max request, 38 GiB cap, ceiling hint, legacy table unchanged.
    func testAutoMaxAndGPUBoundAccounting() {
        let e = MemoryEstimator.reference
        XCTAssertEqual(MemoryConstants.arenaMaxMB, 38912)
        XCTAssertEqual(MemoryConstants.arenaLegacyMaxMB, 24576)
        // dense = the GPU-read set: nil = the default int8; bf16 = dense.bin + FP8 copies (+ the int8 head)
        XCTAssertEqual(e.estimate(ctx: 8192, arena: .auto).denseBytes, 4_800_000_000)
        XCTAssertEqual(e.estimate(ctx: 8192, arena: .auto, dense: .int8).denseBytes, 4_800_000_000)
        XCTAssertEqual(e.estimate(ctx: 8192, arena: .auto, dense: .int8, lmHead: .bf16).denseBytes, 5_600_000_000)
        XCTAssertEqual(e.estimate(ctx: 8192, arena: .auto, dense: .bf16).denseBytes, 13_660_000_000 + 1_400_000_000 + 830_000_000)
        XCTAssertEqual(e.estimate(ctx: 8192, arena: .auto, dense: .bf16, lmHead: .bf16).denseBytes, 15_060_000_000)
        // the auto arena follows the quant (the engine resolves it on its measured GPU dense set)
        XCTAssertEqual(e.estimate(ctx: 1_048_576, arena: .auto, dense: .int8).arenaMB, 24 * 1024)
        XCTAssertEqual(e.estimate(ctx: 1_048_576, arena: .auto, dense: .bf16).arenaMB, 18 * 1024)
        // staging: the engine's prefill_staging_bound (testStagingMirrorsTheEngine)
        XCTAssertEqual(e.stagingBytes(ctx: 1_048_576, chunk: 64), 378_724_352)
        XCTAssertEqual(e.stagingBytes(ctx: 1_048_576, chunk: 256), 906_002_432)
        // planned caches: MTP rows only with spec on; prefix bank with auto; checkpoints with spec off
        XCTAssertEqual(e.estimate(ctx: 524_288, arena: .auto, spec: .auto).kvReservedBytes, 524_288 * 5940)
        XCTAssertEqual(e.estimate(ctx: 524_288, arena: .auto, spec: .auto).gdpBytes, 3 * 31_653_888)
        XCTAssertEqual(e.estimate(ctx: 524_288, arena: .auto, checkpoints: 4).gdpBytes, 6 * 31_653_888)
        XCTAssertEqual(e.estimate(ctx: 524_288, arena: .auto, spec: .mtp, checkpoints: 4).gdpBytes, 2 * 31_653_888)
        // auto-max request: 38 GiB, or min(38, floor(target − planned caches))
        XCTAssertEqual(e.autoMaxRequestMB(ctx: 524_288), 38912)
        XCTAssertEqual(e.autoMaxRequestMB(ctx: 524_288, targetGB: 48), 38912)          // 48 − 2.64 → 45 → 38
        XCTAssertEqual(e.autoMaxRequestMB(ctx: 1_048_576, targetGB: 30), 24 * 1024)     // 30 − 5.22 → 24
        XCTAssertEqual(e.autoMaxRequestMB(ctx: 1_048_576, targetGB: 30, spec: .auto), 24 * 1024)   // 30 − 5.89 → 24
        XCTAssertEqual(e.autoMaxRequestMB(ctx: 1_048_576, targetGB: 4), 0)
        let am = e.estimate(ctx: 524_288, arena: .autoMax, dense: .int8)
        XCTAssertTrue(am.arenaIsAutoMax && !am.arenaIsAuto)
        XCTAssertEqual(am.arenaMB, 38912)
        XCTAssertEqual(am.level, .ok, "auto-max is clamped by the engine at load: never the red 60 % line")
        // 38 GiB + 512K + int8 dense + staging = 4.47 + 38 + 2.58 + 0.06 + 0.35 = 45.5 GiB < 51.84 GiB → no hint
        XCTAssertEqual(am.gpuBoundBytes, am.plannedSetBytes + 378_724_352)
        XCTAssertEqual(MemoryEstimate.gib(am.recommendedWorkingSetBytes), 51.84, accuracy: 0.01)
        XCTAssertFalse(am.exceedsWorkingSet)
        XCTAssertNil(am.ceilingHint)
        // bf16 dense + 38 GiB @ 1M chunk 256: 14.8 + 38 + 5.2 + 0.06 + 0.84 = 58.9 GiB > 51.84 → hint with the sysctl value
        let big = e.estimate(ctx: 1_048_576, arena: .mb(38912), dense: .bf16, chunk: 256)
        XCTAssertTrue(big.exceedsWorkingSet)
        XCTAssertTrue(big.ceilingHint?.contains("sudo sysctl iogpu.wired_limit_mb=49152") == true)
        XCTAssertTrue(big.ceilingHint?.contains("resets on reboot") == true)
        XCTAssertEqual(big.level, .red)
        // manual 32 GiB @ 512K int8: 4.47 + 32 + 2.58 + 0.06 = 39.1 GiB = 61.1 % → red warning (collapse risk under load)
        XCTAssertEqual(e.estimate(ctx: 524_288, arena: .mb(32768), dense: .int8).level, .red)
        XCTAssertEqual(e.estimate(ctx: 524_288, arena: .mb(28672), dense: .int8).level, .ok)
    }

    func testServerAcceptsAutoMax() throws {
        let src = try Repo.text("src/server/config.cpp")
        XCTAssertTrue(src.contains(#"const char* const kArenaAutoMax = "auto-max";"#))
        XCTAssertTrue(src.contains(#"d.field(mo, "model", "memory_target_gb""#))
        XCTAssertTrue(src.contains(#"d.field(mo, "model", "memory_reserve_gb", number_in(4, 16"#))
        let core = try Repo.text("src/core/model.hpp")
        XCTAssertTrue(core.contains("constexpr int64_t kArenaMaxMB = 38912;"), "GUI arenaMaxMB mirrors the engine cap")
        XCTAssertTrue(core.contains("StagingBound prefill_staging_bound(const StagingShape& s);"), "GUI staging mirrors prefill_staging_bound")
    }

    func testFormatting() {
        XCTAssertEqual(Format.duration(25.8), "~26 s")
        XCTAssertEqual(Format.duration(103), "~1.7 min")
        XCTAssertEqual(Format.duration(3303), "~55 min")
        XCTAssertEqual(Format.countdown(760), "12:40")
        XCTAssertEqual(Format.gib(13_660_000_000), "12.7 GiB")
        XCTAssertEqual(ContextPreset.label(for: 1_048_576), "1M")
        XCTAssertTrue(ContextPreset.label(for: 5000).hasPrefix("custom"))
    }

    func testMemoryBarFromStatus() {
        let m = AdminStatus.Memory(footprint: 31_200_000_000, rss: 41_600_000_000, dense: 13_660_000_000, arenaCapacity: 25_769_803_776,
                                   arenaUsed: 15_000_000_000, arenaClamped: false, kvUsed: 84_300_000, kvReserved: 778_567_680,
                                   hwMemsize: 68_719_476_736)
        let bar = MemoryBar(status: m)
        XCTAssertEqual(bar.segments.map(\.name), ["dense", "arena", "KV", "other"])
        XCTAssertEqual(bar.usedBytes, 31_200_000_000)
        XCTAssertEqual(bar.totalBytes, 68_719_476_736)
        // footprint below the parts: other clamps at 0
        let low = MemoryBar(status: .init(footprint: 1, dense: 10, arenaUsed: 10, kvUsed: 1))
        XCTAssertEqual(low.segments.last?.bytes, 0)
        // a perf-arena-automax server reports the GPU-read dense set: the bar uses it
        let i8 = MemoryBar(status: .init(footprint: 31_200_000_000, dense: 13_660_000_000, arenaUsed: 25_000_000_000, kvUsed: 100,
                                          gpuDense: 3_800_000_000))
        XCTAssertEqual(i8.segments[0].bytes, 3_800_000_000)
        XCTAssertEqual(i8.segments[3].bytes, 31_200_000_000 - 3_800_000_000 - 25_000_000_000 - 100)
    }
}
