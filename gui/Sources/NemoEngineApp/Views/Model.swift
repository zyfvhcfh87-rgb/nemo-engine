import NemoKit
import SwiftUI

/// Model tab (design §6): weights folder (picker + presence check of the five files; the GUI
/// never opens them), context presets with the live memory table, arena auto/manual + guard,
/// dense / lm-head / spec / chunk / warm start, idle policy, Load / Unload / Restart.
/// All reload-tier: edits are saved at once and the banner offers "Reload to apply".
struct ModelView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        Form {
            Section {
                ServerActions()
                PendingBanner()
            }

            Section("Weights") {
                HStack {
                    Text(verbatim: model.config.model.weightsDir).font(.system(.body, design: .monospaced)).textSelection(.enabled)
                        .lineLimit(1).truncationMode(.middle)
                    Spacer()
                    Button("Choose…") { model.chooseWeightsFolder() }
                }
                let missing = Set(model.weightsMissing)
                HStack(spacing: 12) {
                    ForEach(WeightsCheck.requiredFiles, id: \.self) { f in
                        Label(f, systemImage: missing.contains(f) ? "xmark.circle.fill" : "checkmark.circle.fill")
                            .foregroundStyle(missing.contains(f) ? .red : .green)
                            .font(.caption)
                            .accessibilityLabel("\(f) \(missing.contains(f) ? "missing" : "present")")
                    }
                }
                FieldIssues(keys: ["model.weights_dir"])
                Picker("Backend", selection: $model.config.model.backend) {
                    Text("Metal (GPU)").tag(Backend.metal)
                    Text("CPU").tag(Backend.cpu)
                }
            }

            Section("Context window") {
                Picker("Preset", selection: $model.config.model.ctx) {
                    ForEach(ContextPreset.all) { Text($0.label).tag($0.tokens) }
                    if !ContextPreset.all.contains(where: { $0.tokens == model.config.model.ctx }) {
                        Text("custom").tag(model.config.model.ctx)
                    }
                }
                .pickerStyle(.segmented)
                LabeledContent("Tokens") {
                    IntField(title: "Context tokens", value: $model.config.model.ctx, width: 110)
                }
                FieldIssues(keys: ["model.ctx"])
                MemoryTable()
                Text("Contexts beyond a few thousand tokens have not been run on real weights yet; int8 idx_k was only validated below 2 048 tokens — Advanced offers dense skip \"router,idx_k\" for long contexts. KV memory is reserved for the whole window but only becomes resident as it fills.")
                    .font(.caption).foregroundStyle(.secondary)
            }

            Section("Expert arena") {
                Picker("Arena size", selection: arenaMode) {
                    Text("Automatic (60 % rule, ≤ 24 GiB)").tag(ArenaMode.auto)
                    Text("Use available memory up to 38 GiB (auto-max)").tag(ArenaMode.autoMax)
                    Text("Manual").tag(ArenaMode.manual)
                }
                if case .mb = model.config.model.arenaMB {
                    LabeledContent("Arena (MiB)") {
                        Stepper(value: arenaMB, in: MemoryConstants.arenaMinMB...MemoryConstants.arenaMaxMB, step: 1024) {
                            Text("\(arenaMB.wrappedValue) MiB (\(arenaMB.wrappedValue / 1024) GiB)").monospacedDigit()
                        }
                    }
                }
                if model.config.model.arenaMB.isAutoMax {
                    LabeledContent("Memory target (GiB, 0 = off)") {
                        Stepper(value: $model.config.model.memoryTargetGB, in: 0...1024, step: 4) {
                            Text(model.config.model.memoryTargetGB == 0 ? "off (up to 38 GiB)" : "\(Int(model.config.model.memoryTargetGB)) GiB")
                                .monospacedDigit()
                        }
                    }
                    FieldIssues(keys: ["model.memory_target_gb"])
                }
                if model.config.model.arenaMB.isAutoMax || arenaMB.wrappedValue > MemoryConstants.arenaLegacyMaxMB {
                    LabeledContent("Keep free for macOS + apps (GiB)") {
                        Stepper(value: $model.config.model.memoryReserveGB, in: MemoryConstants.reserveRangeGB, step: 1) {
                            Text("\(Int(model.config.model.memoryReserveGB)) GiB").monospacedDigit()
                        }
                    }
                    FieldIssues(keys: ["model.memory_reserve_gb"])
                }
                let e = model.estimate
                LabeledContent("Planned set", value: "\(Format.gib(e.plannedSetBytes)) = \(Format.percent(e.plannedFraction)) of RAM · arena \(e.arenaIsAutoMax ? "≤ " : "")\(e.arenaMB / 1024) GiB")
                LabeledContent("GPU-bound incl. prefill staging", value: "\(Format.gib(e.gpuBoundBytes)) · Metal working set \(Format.gib(e.recommendedWorkingSetBytes))")
                FieldIssues(keys: ["model.arena_mb"])
                Text(arenaNote)
                    .font(.caption).foregroundStyle(.secondary)
            }

            Section("Engine") {
                Picker("Dense projections", selection: $model.config.model.dense) {
                    ForEach(Quant.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                }
                Picker("LM head", selection: $model.config.model.lmHead) {
                    ForEach(Quant.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                }
                Picker("Speculative decoding", selection: $model.config.model.spec) {
                    Text("off (prompt cache on)").tag(SpecMode.off)
                    Text("auto (in-memory prompt cache only)").tag(SpecMode.auto)
                    Text("mtp — disables prompt cache").tag(SpecMode.mtp)
                    Text("lookup — disables prompt cache").tag(SpecMode.lookup)
                }
                FieldIssues(keys: ["model.spec"])
                LabeledContent("Prefill chunk") {
                    Stepper(value: $model.config.model.chunk, in: 16...256, step: 16) { Text("\(model.config.model.chunk)").monospacedDigit() }
                }
                FieldIssues(keys: ["model.chunk"])
                Toggle("Warm start (restore the arena snapshot at load)", isOn: $model.config.model.warmStart)
                Picker("Conversation slots", selection: $model.config.model.slots) {
                    Text("1").tag(1)
                    Text("2").tag(2)
                }
                .pickerStyle(.segmented)
                .frame(maxWidth: 320)
                Text("2 slots: two conversations keep their prompt cache (e.g. an agent's side requests no longer evict the main conversation). Each slot reserves a full KV window, so 2 slots are offered up to a 256K context.")
                    .font(.caption).foregroundStyle(.secondary)
                FieldIssues(keys: ["model.slots"])
            }

            Section("Idle") {
                LabeledContent("Unload after (minutes, 0 = never)") {
                    Stepper(value: $model.config.idle.minutes, in: 0...720, step: 5) { Text("\(model.config.idle.minutes)").monospacedDigit() }
                }
                Toggle("Load automatically on the next request", isOn: $model.config.idle.autoload)
                Picker("On start", selection: $model.config.idle.loadOnStart) {
                    Text("Load immediately (eager)").tag(LoadOnStart.eager)
                    Text("Wait for the first request / Load (lazy)").tag(LoadOnStart.lazy)
                }
                Toggle("Unload early under critical memory pressure (the app does this; never mid-generation)",
                       isOn: $model.config.idle.onMemoryPressure)
                Text(idleNote)
                    .font(.caption).foregroundStyle(.secondary)
                FieldIssues(keys: ["idle.minutes"])
            }
        }
        .formStyle(.grouped)
    }

    private var idleNote: String {
        var s = "The first request after an unload pays a full prefill — heavy agent users should pick 30–60 min."
        if let idle = model.status?.idle, !idle.timerImplemented {
            s = "This server build does not run the idle timer (idle.timer \"\(idle.timer ?? "absent")\"); the minutes and autoload apply with a P4 server. " + s
        } else if let line = model.idleSummary() {
            s = "Now: \(line). " + s
        }
        return s
    }

    enum ArenaMode: Hashable { case auto, autoMax, manual }

    private var arenaMode: Binding<ArenaMode> {
        Binding(get: {
            switch model.config.model.arenaMB {
            case .auto: return .auto
            case .autoMax: return .autoMax
            case .mb: return .manual
            }
        }, set: { mode in
            switch mode {
            case .auto: model.config.model.arenaMB = .auto
            case .autoMax: model.config.model.arenaMB = .autoMax
            case .manual:
                if case .mb = model.config.model.arenaMB { return }
                model.config.model.arenaMB = .mb(min(MemoryConstants.arenaLegacyMaxMB, max(MemoryConstants.arenaMinMB, model.estimate.arenaMB)))
            }
        })
    }

    private var arenaNote: String {
        if model.config.model.arenaMB == .auto {
            return "The engine's load-time clamp (available − planned − 6 GiB) still applies; the Dashboard shows \"clamped\" when it does."
        }
        return "Above 24 GiB and with auto-max the engine sizes the arena at load from the memory actually free "
            + "(available − KV/indexer/MTP caches − prefill staging − the reserve), never above 38 GiB (one GPU buffer), "
            + "and refuses to load below 2 GiB. Apps opened after the load can still push the arena out of RAM and "
            + "collapse decode: close heavy apps first. No sysctl change is needed — macOS already allows a "
            + "\(Format.gib(model.estimate.recommendedWorkingSetBytes)) GPU working set."
    }

    private var arenaMB: Binding<Int> {
        Binding(get: {
            if case .mb(let m) = model.config.model.arenaMB { return m }
            return model.estimate.arenaMB
        }, set: { model.config.model.arenaMB = .mb($0) })
    }
}

/// Live memory table: one row per preset (KV reserved, auto arena, planned set, % RAM, cold
/// prefill of the full window), the current context highlighted.
struct MemoryTable: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        let rows = model.estimator.presetTable(arena: model.config.model.arenaMB, slots: max(1, min(2, model.config.model.slots)),
                                               dense: model.config.model.dense, chunk: model.config.model.chunk,
                                               targetGB: model.config.model.memoryTargetGB,
                                               lmHead: model.config.model.lmHead, spec: model.config.model.spec,
                                               checkpoints: model.config.model.advanced.prefixCheckpoints, prefillBlock: model.config.model.advanced.prefillBlock)
        Grid(alignment: .trailing, horizontalSpacing: 14, verticalSpacing: 4) {
            GridRow {
                Text("Preset").gridColumnAlignment(.leading)
                Text("KV reserved")
                Text(model.config.model.arenaMB == .auto ? "Auto arena" : model.config.model.arenaMB.isAutoMax ? "Arena (max)" : "Arena")
                Text("Planned set")
                Text("Full-window prefill")
            }
            .font(.caption.bold())
            Divider()
            ForEach(rows, id: \.preset.tokens) { r in
                let e = r.estimate
                let current = r.preset.tokens == model.config.model.ctx
                GridRow {
                    Text(r.preset.label + (current ? " ◀" : "")).gridColumnAlignment(.leading)
                    Text(Format.gib(e.kvReservedBytes, digits: 2))
                    Text("\(e.arenaMB / 1024) GiB")
                    Text("\(Format.gib(e.plannedSetBytes)) (\(Format.percent(e.plannedFraction, digits: 0)))")
                        .foregroundStyle(e.level == .red ? .red : e.level == .amber ? .orange : .primary)
                    Text(Format.duration(e.coldPrefillSeconds))
                }
                .font(.system(.caption, design: .monospaced))
                .fontWeight(current ? .bold : .regular)
                .accessibilityElement(children: .combine)
            }
        }
        .padding(.vertical, 4)
    }
}
