import Foundation

/// Memory math for the Model tab (design §4 "Context window and memory"). These constants are
/// what the GUI uses before the first load; afterwards /admin/status.memory carries the engine's
/// own numbers (kv_reserved, arena_capacity, dense, arena_clamped).
public enum MemoryConstants {
    /// KV 8 DSA layers × 528 B + indexer 8 × 132 B + MTP-head cache 660 B = 5 940 B/token
    /// (src/server/config.cpp `auto_arena_mb` uses the same 5940).
    public static let kvBytesPerToken: Int64 = 8 * 528 + 8 * 132 + 660
    /// GDP recurrent state, independent of ctx.
    public static let gdpBytes: Int64 = 60 << 20
    /// int8 dense set as the engine maps it (≈ 12.7 GiB).
    public static let denseBytes: Int64 = 13_660_000_000
    /// The reference machine of the §4 table.
    public static let referenceRAM: Int64 = 64 << 30
    public static let gib = Double(1 << 30)
    public static let arenaMinMB = 8192
    /// Manual arena ceiling: the expert arena is ONE no-copy MTLBuffer and Metal refuses buffers above
    /// maxBufferLength (38.88 GiB on the M5 Max; 38 GiB works, 39 GiB returns nil) — perf-arena-automax.
    public static let arenaMaxMB = 38912
    /// Up to here the engine keeps the legacy load-time clamp (`auto` never goes above it); above it, and for
    /// `auto-max`, the extended clamp (available − planned caches − prefill staging − reserve, no floor).
    public static let arenaLegacyMaxMB = 24576
    /// Dense bytes the GPU actually reads (engine `NemoModel::gpu_dense_bytes`): int8 dense + int8 head ≈ 3.5 GiB
    /// GPU-bound, ≈ 4.8 GB non-arena footprint measured live (rounded up to the footprint); bf16 = dense.bin.
    public static let int8DenseBytes: Int64 = 4_800_000_000
    public static let bf16DenseBytes: Int64 = denseBytes
    /// Metal's recommendedMaxWorkingSetSize at `iogpu.wired_limit_mb = 0` measured on the 64 GB M5 Max:
    /// 55 662 788 608 B = 51.84 GiB ≈ 0.81 × RAM (docs/research/residency-set-spike.md). The GUI's estimate
    /// before a load; /admin/status.memory.recommended_working_set carries the device's own number.
    public static let recommendedWorkingSetFraction = 0.81
    /// Worst-case prefill DSA indexer-scores staging per chunk: 8 indexer layers × chunk × ctx × 4 B
    /// (engine `prefill_staging_bytes`; 2 GiB at 1M / chunk 64).
    public static let indexerLayers: Int64 = 8
    /// `model.memory_reserve_gb` default (extended clamp reserve) and its range; `model.memory_target_gb` 0 = off.
    public static let defaultReserveGB = 6.0
    public static let reserveRangeGB: ClosedRange<Double> = 4...16
    public static let targetRangeGB: ClosedRange<Double> = 8...1024
    /// The session-only ceiling hint (MiB) shown only when the GPU-bound set exceeds the recommended working set.
    public static let wiredLimitHintMB = 49152
    /// The measured guard line: a planned set above 60 % of RAM collapses decode (REPORT-arena.md).
    public static let guardFraction = 0.60
    /// Below this the auto arena is flagged amber (§4 Validation).
    public static let arenaAmberMB = 16384
    /// Cold prefill rate used for the "full window" lower bound (~3 ms/token from 512-token runs).
    public static let prefillMsPerToken = 3.15
    /// design §5.4.9: `model.slots = 2` is offered up to a 256K context (each slot reserves a full window).
    public static let twoSlotMaxCtx = 262_144
}

public struct ContextPreset: Sendable, Hashable, Identifiable {
    public let label: String
    public let tokens: Int
    public var id: Int { tokens }

    public static let all: [ContextPreset] = [
        .init(label: "8K", tokens: 8192), .init(label: "32K", tokens: 32768), .init(label: "128K", tokens: 131_072),
        .init(label: "256K", tokens: 262_144), .init(label: "512K", tokens: 524_288), .init(label: "1M", tokens: 1_048_576),
    ]
    public static func label(for ctx: Int) -> String {
        all.first(where: { $0.tokens == ctx })?.label ?? "custom (\(ctx.formatted()))"
    }
}

public enum MemoryLevel: String, Sendable, Equatable {
    case ok
    case amber   // auto arena had to go below 16 GiB
    case red     // planned set above 60 % of RAM with a manual arena
}

/// `ArenaSetting` → the engine's arena policy names (`"auto"`, `"auto-max"`, manual MiB).
public extension ArenaSetting {
    var isAutoMax: Bool { if case .autoMax = self { return true } else { return false } }
}

public struct MemoryEstimate: Sendable, Equatable {
    public let ctx: Int
    public let ramBytes: Int64
    public let denseBytes: Int64
    /// KV + indexer + MTP rows for the whole window ("KV caches reserved").
    public let kvReservedBytes: Int64
    public let gdpBytes: Int64
    /// The arena that would be used (auto rule or the manual value), bytes.
    public let arenaBytes: Int64
    public let arenaIsAuto: Bool
    /// dense + arena + KV + GDP: what the engine's guards count.
    public let plannedSetBytes: Int64
    /// `model.slots`: KV and GDP state are reserved once per slot.
    public let slots: Int
    public let coldPrefillSeconds: Double
    public let level: MemoryLevel
    /// `auto-max`: `arenaBytes` is the request (38 GiB, or target − planned); the engine clamps it at load to
    /// the measured headroom, so the real arena is at most this.
    public var arenaIsAutoMax: Bool = false
    /// Worst-case prefill staging (8 × chunk × ctx × 4 B; Metal).
    public var stagingBytes: Int64 = 0
    /// GPU-bound set + staging vs Metal's recommended working set (0.81 × RAM before a load).
    public var recommendedWorkingSetBytes: Int64 = 0

    public var plannedFraction: Double { Double(plannedSetBytes) / Double(ramBytes) }
    /// dense + arena + KV + GDP + staging: what the engine compares with recommendedMaxWorkingSetSize.
    public var gpuBoundBytes: Int64 { plannedSetBytes + stagingBytes }
    /// The `sudo sysctl iogpu.wired_limit_mb` hint is offered only when this is true (default 0 already gives
    /// 51.84 GiB on the 64 GB M5 Max; raising it is a session-only ceiling, never more RAM).
    public var exceedsWorkingSet: Bool { recommendedWorkingSetBytes > 0 && gpuBoundBytes > recommendedWorkingSetBytes }
    public var ceilingHint: String? {
        guard exceedsWorkingSet else { return nil }
        return "GPU-bound \(Format.gib(gpuBoundBytes)) exceeds Metal's working-set ceiling \(Format.gib(recommendedWorkingSetBytes)): "
            + "lower the arena or context. Raising it is a session-only ceiling (sudo sysctl iogpu.wired_limit_mb="
            + "\(MemoryConstants.wiredLimitHintMB); resets on reboot; leave ≥ 10 GiB for macOS)."
    }
    public var arenaMB: Int { Int(arenaBytes >> 20) }

    public static func gib(_ bytes: Int64) -> Double { Double(bytes) / MemoryConstants.gib }
}

public struct MemoryEstimator: Sendable {
    public var ramBytes: Int64
    public var denseBytes: Int64

    public init(ramBytes: Int64 = Int64(ProcessInfo.processInfo.physicalMemory), denseBytes: Int64 = MemoryConstants.denseBytes) {
        self.ramBytes = ramBytes
        self.denseBytes = denseBytes
    }

    /// The 64 GB Mac of the §4 table.
    public static let reference = MemoryEstimator(ramBytes: MemoryConstants.referenceRAM)

    /// KV + indexer + MTP reservation for `ctx` tokens (without GDP).
    public func kvReserved(ctx: Int) -> Int64 { Int64(ctx) * MemoryConstants.kvBytesPerToken }

    /// What the auto rule subtracts: KV reservation + GDP state.
    public func plannedKV(ctx: Int) -> Int64 { kvReserved(ctx: ctx) + MemoryConstants.gdpBytes }

    /// `arena = min(24 GiB, floor(0.60 × RAM − dense − slots × planned(ctx)))`, floor 8 GiB, in MiB —
    /// the same rule as the server's `auto_arena_mb` (which uses dense.bin's real size; P4: one window per slot).
    public func autoArenaMB(ctx: Int, slots: Int = 1) -> Int {
        let planned = Double(plannedKV(ctx: ctx)) * Double(max(1, slots))
        let a = ((MemoryConstants.guardFraction * Double(ramBytes) - Double(denseBytes) - planned)
            / MemoryConstants.gib).rounded(.down)
        let clamped = max(8.0, min(24.0, a))
        return Int(clamped) * 1024
    }

    /// Dense bytes the GPU reads for `model.dense` (int8 ≈ 4.8 GB footprint, bf16 = dense.bin).
    public func gpuDenseBytes(_ q: Quant) -> Int64 { q == .int8 ? MemoryConstants.int8DenseBytes : denseBytes }

    /// Worst-case prefill DSA indexer staging of one chunk (engine `prefill_staging_bytes`).
    public func stagingBytes(ctx: Int, chunk: Int) -> Int64 {
        MemoryConstants.indexerLayers * Int64(max(0, chunk)) * Int64(max(0, ctx)) * 4
    }

    /// `auto-max` request (engine `auto_max_request_bytes`), MiB: target 0 → 38 GiB; else
    /// min(38 GiB, floor(target − planned caches)) (0 when the target does not cover the caches).
    public func autoMaxRequestMB(ctx: Int, slots: Int = 1, targetGB: Double = 0) -> Int {
        guard targetGB > 0 else { return MemoryConstants.arenaMaxMB }
        let planned = Double(plannedKV(ctx: ctx)) * Double(max(1, slots))
        let room = ((targetGB * MemoryConstants.gib - planned) / MemoryConstants.gib).rounded(.down)
        return room <= 0 ? 0 : min(MemoryConstants.arenaMaxMB, Int(room) * 1024)
    }

    /// `slots` multiplies the KV + GDP reservation (each slot holds a full window). The auto arena subtracts
    /// one window per slot, as the server's `auto_arena_mb(…, slots)` does.
    /// `dense`: nil keeps the design §4 table's accounting (the dense.bin size); `.int8` / `.bf16` count the
    /// dense bytes the GPU actually reads (engine guards since perf-arena-automax). `chunk` sizes the
    /// prefill staging term (`stagingBytes`); `targetGB` is `model.memory_target_gb` (auto-max only).
    public func estimate(ctx: Int, arena: ArenaSetting, slots: Int = 1, dense: Quant? = nil, chunk: Int = 64,
                         targetGB: Double = 0) -> MemoryEstimate {
        let isAuto: Bool
        let arenaMB: Int
        switch arena {
        case .auto:
            isAuto = true
            arenaMB = autoArenaMB(ctx: ctx, slots: slots)
        case .autoMax:
            isAuto = false
            arenaMB = autoMaxRequestMB(ctx: ctx, slots: slots, targetGB: targetGB)
        case .mb(let m):
            isAuto = false
            arenaMB = m
        }
        let dBytes = dense.map(gpuDenseBytes) ?? denseBytes
        let arenaBytes = Int64(arenaMB) << 20
        let n = Int64(max(1, slots))
        let kv = kvReserved(ctx: ctx) * n
        let gdp = MemoryConstants.gdpBytes * n
        let planned = dBytes + arenaBytes + kv + gdp
        let level: MemoryLevel
        if !isAuto && !arena.isAutoMax && Double(planned) > MemoryConstants.guardFraction * Double(ramBytes) {
            level = .red
        } else if isAuto && arenaMB < MemoryConstants.arenaAmberMB {
            level = .amber
        } else {
            level = .ok
        }
        var e = MemoryEstimate(
            ctx: ctx, ramBytes: ramBytes, denseBytes: dBytes, kvReservedBytes: kv, gdpBytes: gdp,
            arenaBytes: arenaBytes, arenaIsAuto: isAuto, plannedSetBytes: planned, slots: Int(n),
            coldPrefillSeconds: Double(ctx) * MemoryConstants.prefillMsPerToken / 1000.0, level: level)
        e.arenaIsAutoMax = arena.isAutoMax
        e.stagingBytes = stagingBytes(ctx: ctx, chunk: chunk)
        e.recommendedWorkingSetBytes = Int64(MemoryConstants.recommendedWorkingSetFraction * Double(ramBytes))
        return e
    }

    /// One row per context preset (the live table in the Model tab).
    public func presetTable(arena: ArenaSetting = .auto, slots: Int = 1, dense: Quant? = nil, chunk: Int = 64,
                            targetGB: Double = 0) -> [(preset: ContextPreset, estimate: MemoryEstimate)] {
        ContextPreset.all.map {
            ($0, estimate(ctx: $0.tokens, arena: arena, slots: slots, dense: dense, chunk: chunk, targetGB: targetGB))
        }
    }
}

public enum Format {
    public static func gib(_ bytes: Int64, digits: Int = 1) -> String {
        String(format: "%.\(digits)f GiB", MemoryEstimate.gib(bytes))
    }
    public static func gb(_ bytes: Int64, digits: Int = 1) -> String {
        String(format: "%.\(digits)f GB", Double(bytes) / 1e9)
    }
    public static func duration(_ seconds: Double) -> String {
        if seconds < 90 { return "~\(Int(seconds.rounded())) s" }
        let m = seconds / 60
        if m < 10 { return String(format: "~%.1f min", m) }
        return "~\(Int(m.rounded())) min"
    }
    /// "12:40"; from one hour on "1:02:03" (idle.minutes goes up to 720).
    public static func countdown(_ seconds: Double) -> String {
        let s = max(0, Int(seconds.rounded()))
        if s >= 3600 { return String(format: "%d:%02d:%02d", s / 3600, (s / 60) % 60, s % 60) }
        return String(format: "%d:%02d", s / 60, s % 60)
    }
    public static func percent(_ f: Double, digits: Int = 1) -> String { String(format: "%.\(digits)f %%", f * 100) }
}

/// The Dashboard memory bar (design §1): dense / arena / KV / other against physical RAM.
public struct MemoryBar: Sendable, Equatable {
    public struct Segment: Sendable, Equatable, Identifiable {
        public let name: String
        public let bytes: Int64
        public var id: String { name }
    }
    public let segments: [Segment]
    public let totalBytes: Int64

    public init(segments: [Segment], totalBytes: Int64) {
        self.segments = segments
        self.totalBytes = totalBytes
    }

    /// From a live status: dense, the arena in use, KV in use; "other" = footprint − the three
    /// (never negative).
    public init(status m: AdminStatus.Memory) {
        let dense = m.gpuDense ?? m.dense ?? 0   // the GPU-read dense set when the server reports it
        let arena = m.arenaUsed ?? 0
        let kv = m.kvUsed ?? 0
        let fp = m.footprint ?? 0
        let other = max(0, fp - dense - arena - kv)
        self.segments = [
            .init(name: "dense", bytes: dense), .init(name: "arena", bytes: arena), .init(name: "KV", bytes: kv),
            .init(name: "other", bytes: other),
        ]
        self.totalBytes = m.hwMemsize ?? MemoryConstants.referenceRAM
    }

    /// Before the first load: the planned set of an estimate.
    public init(estimate e: MemoryEstimate) {
        self.segments = [
            .init(name: "dense", bytes: e.denseBytes), .init(name: "arena", bytes: e.arenaBytes),
            .init(name: "KV", bytes: e.kvReservedBytes), .init(name: "other", bytes: e.gdpBytes),
        ]
        self.totalBytes = e.ramBytes
    }

    public var usedBytes: Int64 { segments.reduce(0) { $0 + $1.bytes } }
}
