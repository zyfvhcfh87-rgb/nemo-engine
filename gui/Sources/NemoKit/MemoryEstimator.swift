import Foundation

/// Memory math for the Model tab (design §4 "Context window and memory"). These constants are
/// what the GUI uses before the first load; afterwards /admin/status.memory carries the engine's
/// own numbers (kv_reserved, arena_capacity, dense, arena_clamped). The arithmetic mirrors the
/// engine's load-time budget (src/core/model.cpp `auto_arena_bytes`, `prefill_staging_bound`,
/// `ArenaBudgetInfo::planned_bytes`; perf2-budget-exact).
public enum MemoryConstants {
    /// KV 8 DSA layers × 528 B + indexer 8 × 132 B = 5 280 B/token per slot (always reserved).
    public static let kvIdxBytesPerToken: Int64 = 8 * 528 + 8 * 132
    /// MTP-head KV + indexer cache, 660 B/token per slot: allocated only when a speculative mode can use it
    /// (`model.spec` ≠ off; engine `EngineConfig::mtp_caches`).
    public static let mtpBytesPerToken: Int64 = 528 + 132
    /// KV + indexer + MTP = 5 940 B/token (the spec-on reservation).
    public static let kvBytesPerToken: Int64 = kvIdxBytesPerToken + mtpBytesPerToken
    /// One GDP state slot: 32 GDP layers × 989 184 B (REPORT-perf-prefix-ckpt §4). The store holds 2 per KV slot
    /// (live + verify scratch), + `model.advanced.prefix_checkpoints` per slot with spec off, + 1 prefix bank with spec auto.
    public static let gdpSlotBytes: Int64 = 31_653_888
    /// Live + verify scratch for one KV slot (63.3 MB, ctx-independent).
    public static let gdpBytes: Int64 = 2 * gdpSlotBytes
    /// dense.bin as shipped (12.72 GiB): what a bf16 dense load maps for GPU reads.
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
    /// Dense bytes the GPU reads (engine `NemoModel::gpu_dense_bytes`) with `model.dense = int8` and the int8 head:
    /// int8 codes + scales 2.18 GB + int8 head 0.83 GB + load-time FP8 copies 1.38 GB + live BF16 ranges 0.09 GB
    /// ≈ 4.5 GB, rounded up to the 4.8 GB non-arena footprint measured live.
    public static let int8DenseBytes: Int64 = 4_800_000_000
    /// `model.dense = bf16`: the whole dense.bin mapping + the load-time FP8 copies (1.38 GB, rounded up).
    public static let bf16DenseBytes: Int64 = denseBytes + 1_400_000_000
    /// `model.lm_head`: the int8 head adds 0.83 GB of codes + scales to a bf16 dense load; a bf16 head with int8 dense
    /// keeps the 1.61 GB BF16 matrix GPU-visible instead of the 0.83 GB int8 copy (+0.78 GB, rounded up).
    public static let int8HeadBytes: Int64 = 830_000_000
    public static let bf16HeadExtraBytes: Int64 = 800_000_000
    /// Metal's recommendedMaxWorkingSetSize at `iogpu.wired_limit_mb = 0` measured on the 64 GB M5 Max:
    /// 55 662 788 608 B = 51.84 GiB ≈ 0.81 × RAM (docs/research/residency-set-spike.md). The GUI's estimate
    /// before a load; /admin/status.memory.recommended_working_set carries the device's own number.
    public static let recommendedWorkingSetFraction = 0.81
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

/// Worst-case Metal scratch of one prefill forward (engine `prefill_staging_bound(released_staging_shape(chunk, ctx))`,
/// src/core/model.cpp; perf2-budget-exact). Released dims: 32 GDP layers (18 528 scratch floats per row), 8 DSA layers
/// (16 heads × 256, top-k 2048, indexers), 28 MoE layers top-10 × 4096 hidden, vocab 262 144, split-K MQA at 128 keys.
public enum StagingBound {
    static let mib: Int64 = 1 << 20
    static func al256(_ b: Int64) -> Int64 { (b + 255) / 256 * 256 }
    static func cap(_ b: Int64, _ minCap: Int64) -> Int64 {
        var c = minCap
        while c < b { c *= 2 }
        return c
    }
    /// A private reusable buffer at its largest: its capacity + the replaced half-size buffer queued work still holds.
    static func privatePeak(_ b: Int64, _ minCap: Int64) -> Int64 {
        guard b > 0 else { return 0 }
        let c = cap(b, minCap)
        return c > minCap ? c + c / 2 : c
    }
    /// Bytes; `logitsRows` nil = every chunk row read out (eval / probe worst case, what the engine's clamp counts).
    /// `block`: `model.advanced.prefill_block` (0, or below two chunks: no extra terms).
    public static func bytes(chunk: Int, ctx: Int, logitsRows: Int? = nil, block: Int = 0) -> Int64 {
        guard chunk > 0, ctx > 0 else { return 0 }
        let n = Int64(chunk), keys = Int64(ctx), rows = Int64(logitsRows ?? chunk)
        let nc = n * 10
        var d = 8 * al256(n * 16 * 4)                                              // sparse MQA lse
        d += 28 * (2 * al256(nc * 32) + 2 * al256(nc * 16) + 2 * al256(nc * 4))    // expert call tables + combine
        d += Int64(32 + 8 + 28 + 4) * 4096                                         // per-op alignment slack
        // Block prefill: the most rows one block holds (it absorbs a rest of < 256), 8 K expert calls' tables, workspace.
        let b = block >= 2 * chunk ? min(keys, Int64(block) + 255) : 0
        var workspace: Int64 = 0
        if b > 0 {
            let pieces = (b + n - 1) / n + 1, bnc = b * 10, ops = bnc / 2048 + 512 / 64 + 2
            var db = 8 * pieces * al256(n * 16 * 4) + pieces * Int64(32 + 8 + 4) * 4096
            db += 2 * al256(bnc * 32) + 2 * al256(bnc * 16) + 2 * al256(bnc * 4) + (ops + pieces) * 4096
            d = max(d, db)
            let perRow: Int64 = 3 * 3072 + 3 * 512 + 768 + 10 * 768 + 3072
            let dsa: Int64 = 2 * 16 * 256 + 2 * 256 + 128 + 3072 + 4 * 128 + 4 + 2048
            let perPart: Int64 = 7 * 3072 + 20_064 + dsa + 2 * 768 + 4096 + 16384
            workspace = ((b * perRow + n * perPart) * 4 + 64 * 256 + 16383) / 16384 * 16384
        }
        let readout = rows * 262_144 * 4
        let shared = 2 * d + 2 * cap(max(d, readout), 4 * mib)
        let gdp = privatePeak(n * 18_528 * 4 + 6 * 256, mib)
        let experts = privatePeak(max(nc, min(b * 10, 2048)) * 4096 * 4, mib)
        let ld = (keys + 3) & ~3
        let scores = privatePeak(max(min(n * ld * 4, 64 * mib), ld * 4), mib)
        let perQ: Int64 = 16 * 16 * 257 * 4
        let mrows = min(n, max(1, (32 * mib) / perQ))
        let mqa = privatePeak(al256(mrows * 16 * 16 * 256 * 4) + mrows * 16 * 16 * 4, mib)
        let mma = privatePeak(n * 65_536, 16 * mib)
        return shared + gdp + experts + scores + mib + mqa + mma + workspace + 32 * mib
    }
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
    /// KV + indexer (+ MTP rows when spec is on) for the whole window ("KV caches reserved").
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
    /// Worst-case prefill scratch (staging + private reusable buffers; engine `prefill_staging_bytes`, Metal).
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

    /// KV + indexer (+ MTP rows when `spec` ≠ off) reserved for `ctx` tokens, one slot (without GDP).
    public func kvReserved(ctx: Int, spec: SpecMode = .off) -> Int64 {
        Int64(ctx) * (spec == .off ? MemoryConstants.kvIdxBytesPerToken : MemoryConstants.kvBytesPerToken)
    }

    /// GDP state store of one slot: live + verify scratch, + prefix checkpoints (spec off only: the engine host reserves
    /// them for plain decoding), + the prefix bank (spec auto).
    public func gdpReserved(spec: SpecMode = .off, checkpoints: Int = 0) -> Int64 {
        let n = 2 + (spec == .off ? max(0, checkpoints) : 0) + (spec == .auto ? 1 : 0)
        return Int64(n) * MemoryConstants.gdpSlotBytes
    }

    /// Every cache the engine plans for one slot (`ArenaBudgetInfo::planned_bytes`).
    public func plannedKV(ctx: Int, spec: SpecMode = .off, checkpoints: Int = 0) -> Int64 {
        kvReserved(ctx: ctx, spec: spec) + gdpReserved(spec: spec, checkpoints: checkpoints)
    }

    /// Dense bytes the GPU reads for `model.dense` / `model.lm_head` (engine `gpu_dense_bytes`); nil = the default int8.
    public func gpuDenseBytes(_ q: Quant?, lmHead: Quant = .int8) -> Int64 {
        switch q ?? .int8 {
        case .int8: return MemoryConstants.int8DenseBytes + (lmHead == .bf16 ? MemoryConstants.bf16HeadExtraBytes : 0)
        case .bf16:
            return denseBytes + (MemoryConstants.bf16DenseBytes - MemoryConstants.denseBytes)
                + (lmHead == .int8 ? MemoryConstants.int8HeadBytes : 0)
        }
    }

    /// Worst-case prefill scratch (engine `prefill_staging_bytes`): ~0.35 GiB at chunk 64 from 256K on.
    public func stagingBytes(ctx: Int, chunk: Int, prefillBlock: Int = 0) -> Int64 {
        StagingBound.bytes(chunk: chunk, ctx: ctx, block: prefillBlock)
    }

    /// `arena = min(24 GiB, floor(0.60 × RAM − GPU dense − slots × planned caches − prefill staging))`, floor 8 GiB, in
    /// MiB — the engine's `auto_arena_bytes`, which it applies at load on the numbers it measures (perf2-budget-exact).
    public func autoArenaMB(ctx: Int, slots: Int = 1, dense: Quant? = nil, lmHead: Quant = .int8, spec: SpecMode = .off,
                            checkpoints: Int = 0, chunk: Int = 64, prefillBlock: Int = 0) -> Int {
        let planned = Double(plannedKV(ctx: ctx, spec: spec, checkpoints: checkpoints)) * Double(max(1, slots))
        let a = ((MemoryConstants.guardFraction * Double(ramBytes) - Double(gpuDenseBytes(dense, lmHead: lmHead)) - planned
            - Double(stagingBytes(ctx: ctx, chunk: chunk, prefillBlock: prefillBlock))) / MemoryConstants.gib).rounded(.down)
        let clamped = max(8.0, min(24.0, a))
        return Int(clamped) * 1024
    }

    /// `auto-max` request (engine `auto_max_request_bytes`), MiB: target 0 → 38 GiB; else
    /// min(38 GiB, floor(target − planned caches)) (0 when the target does not cover the caches).
    public func autoMaxRequestMB(ctx: Int, slots: Int = 1, targetGB: Double = 0, spec: SpecMode = .off,
                                 checkpoints: Int = 0) -> Int {
        guard targetGB > 0 else { return MemoryConstants.arenaMaxMB }
        let planned = Double(plannedKV(ctx: ctx, spec: spec, checkpoints: checkpoints)) * Double(max(1, slots))
        let room = ((targetGB * MemoryConstants.gib - planned) / MemoryConstants.gib).rounded(.down)
        return room <= 0 ? 0 : min(MemoryConstants.arenaMaxMB, Int(room) * 1024)
    }

    /// `slots` multiplies the KV + GDP reservation (each slot holds a full window). `dense` / `lmHead`: the GPU-read
    /// dense set (nil = the default int8); `spec` decides the MTP caches and the prefix bank, `checkpoints` is
    /// `model.advanced.prefix_checkpoints`; `chunk` sizes the prefill staging term; `targetGB` is
    /// `model.memory_target_gb` (auto-max only). The same accounting as the engine's `ArenaBudgetInfo`.
    public func estimate(ctx: Int, arena: ArenaSetting, slots: Int = 1, dense: Quant? = nil, chunk: Int = 64,
                         targetGB: Double = 0, lmHead: Quant = .int8, spec: SpecMode = .off,
                         checkpoints: Int = 0, prefillBlock: Int = 0) -> MemoryEstimate {
        let isAuto: Bool
        let arenaMB: Int
        switch arena {
        case .auto:
            isAuto = true
            arenaMB = autoArenaMB(ctx: ctx, slots: slots, dense: dense, lmHead: lmHead, spec: spec,
                                  checkpoints: checkpoints, chunk: chunk, prefillBlock: prefillBlock)
        case .autoMax:
            isAuto = false
            arenaMB = autoMaxRequestMB(ctx: ctx, slots: slots, targetGB: targetGB, spec: spec, checkpoints: checkpoints)
        case .mb(let m):
            isAuto = false
            arenaMB = m
        }
        let dBytes = gpuDenseBytes(dense, lmHead: lmHead)
        let arenaBytes = Int64(arenaMB) << 20
        let n = Int64(max(1, slots))
        let kv = kvReserved(ctx: ctx, spec: spec) * n
        let gdp = gdpReserved(spec: spec, checkpoints: checkpoints) * n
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
        e.stagingBytes = stagingBytes(ctx: ctx, chunk: chunk, prefillBlock: prefillBlock)
        e.recommendedWorkingSetBytes = Int64(MemoryConstants.recommendedWorkingSetFraction * Double(ramBytes))
        return e
    }

    /// One row per context preset (the live table in the Model tab).
    public func presetTable(arena: ArenaSetting = .auto, slots: Int = 1, dense: Quant? = nil, chunk: Int = 64,
                            targetGB: Double = 0, lmHead: Quant = .int8, spec: SpecMode = .off,
                            checkpoints: Int = 0, prefillBlock: Int = 0) -> [(preset: ContextPreset, estimate: MemoryEstimate)] {
        ContextPreset.all.map {
            ($0, estimate(ctx: $0.tokens, arena: arena, slots: slots, dense: dense, chunk: chunk, targetGB: targetGB,
                          lmHead: lmHead, spec: spec, checkpoints: checkpoints, prefillBlock: prefillBlock))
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
