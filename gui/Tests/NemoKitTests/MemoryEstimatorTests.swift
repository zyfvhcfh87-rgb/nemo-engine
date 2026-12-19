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

    let table: [Row] = [
        Row(label: "8K", kvGiB: "0.05", autoArenaGiB: 24, plannedGiB: "36.8", prefill: 25),
        Row(label: "32K", kvGiB: "0.18", autoArenaGiB: 24, plannedGiB: "37.0", prefill: 1.7 * 60),
        Row(label: "128K", kvGiB: "0.73", autoArenaGiB: 24, plannedGiB: "37.5", prefill: 7 * 60),
        Row(label: "256K", kvGiB: "1.45", autoArenaGiB: 24, plannedGiB: "38.2", prefill: 14 * 60),
        Row(label: "512K", kvGiB: "2.90", autoArenaGiB: 22, plannedGiB: "37.7", prefill: 27 * 60),
        Row(label: "1M", kvGiB: "5.80", autoArenaGiB: 19, plannedGiB: "37.6", prefill: 55 * 60),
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
        XCTAssertEqual(rows[0].estimate.plannedFraction, 0.575, accuracy: 0.001)   // "57 %" (36.83 / 64, truncated)
        XCTAssertEqual(String(format: "%.1f", rows[3].estimate.plannedFraction * 100), "59.7")
        XCTAssertEqual(String(format: "%.1f", rows[5].estimate.plannedFraction * 100), "58.7")
    }

    func testConstantsMatchTheServer() throws {
        XCTAssertEqual(MemoryConstants.kvBytesPerToken, 5940)
        let src = try Repo.text("src/server/config.cpp")
        XCTAssertTrue(src.contains("double(ctx) * 5940.0 + 60.0 * double(1 << 20)"), "auto_arena_mb planned(ctx) changed")
        XCTAssertTrue(src.contains("double(std::max(1, slots)) * (double(ctx) * 5940.0"), "auto_arena_mb per-slot rule changed")
        XCTAssertTrue(src.contains("std::max(8.0, std::min(24.0, a))"), "auto_arena_mb clamp changed")
        XCTAssertTrue(src.contains("0.60 * double(ram)"), "auto_arena_mb 60 % rule changed")
        // /admin/status example in §5.3: kv_reserved at 128K
        XCTAssertEqual(MemoryEstimator.reference.kvReserved(ctx: 131_072), 778_567_680)
    }

    func testAutoArenaRule() {
        let e = MemoryEstimator.reference
        XCTAssertEqual(e.autoArenaMB(ctx: 2048), 24576)
        XCTAssertEqual(e.autoArenaMB(ctx: 1_048_576), 19 * 1024)
        // 2 slots subtract two windows (server auto_arena_mb(…, slots)): 1M ≈ 5.9 GiB per window → 13 GiB
        XCTAssertEqual(e.autoArenaMB(ctx: 1_048_576, slots: 2), 13 * 1024)
        XCTAssertEqual(e.autoArenaMB(ctx: 2048, slots: 2), 24576)
        // floor 8 GiB on a small machine
        let small = MemoryEstimator(ramBytes: 32 << 30)
        XCTAssertEqual(small.autoArenaMB(ctx: 1_048_576), 8192)
        XCTAssertEqual(small.estimate(ctx: 1_048_576, arena: .auto).level, .amber)
        // 48 GB: auto below 16 GiB → amber
        XCTAssertEqual(MemoryEstimator(ramBytes: 48 << 30).estimate(ctx: 131_072, arena: .auto).level, .amber)
    }

    func testManualArenaGuard() {
        let e = MemoryEstimator.reference
        XCTAssertEqual(e.estimate(ctx: 8192, arena: .mb(24576)).level, .ok)   // 36.8 GiB = 57.5 %
        let over = e.estimate(ctx: 1_048_576, arena: .mb(24576))
        XCTAssertEqual(over.level, .red)
        XCTAssertGreaterThan(over.plannedFraction, 0.60)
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
    }
}
