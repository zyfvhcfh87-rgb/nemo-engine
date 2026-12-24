import NemoKit
import SwiftUI

/// Advanced tab (design §4 "Advanced", §6): network (API key in Keychain, LAN bind, port, CORS,
/// max body, queue), the collapsed engine knobs (all reload-tier), model names, engine path,
/// real-run lock, logging and app settings.
struct AdvancedView: View {
    @Environment(AppModel.self) private var model
    @State private var keyDraft = ""
    @State private var showKey = false
    @State private var engineOpen = false

    var body: some View {
        @Bindable var model = model
        Form {
            Section {
                PendingBanner()
            }
            Section("Network") {
                LabeledContent("Port") {
                    HStack {
                        IntField(title: "Port", value: $model.config.network.port)
                        Button("Use next free port") { model.useNextFreePort() }
                    }
                }
                FieldIssues(keys: ["network.port"])
                Toggle("Serve the local network (bind 0.0.0.0; needs an API key)", isOn: lanBind)
                FieldIssues(keys: ["network.host"])
                Toggle("Require an API key (Authorization: Bearer or x-api-key)", isOn: $model.config.network.apiKeyEnabled)
                HStack {
                    if showKey {
                        TextField("API key", text: $keyDraft)
                    } else {
                        SecureField("API key", text: $keyDraft)
                    }
                    Button(showKey ? "Hide" : "Show") { showKey.toggle() }
                    Button("Generate") { keyDraft = Keychain.generateKey() }
                    Button("Save to Keychain") { model.setAPIKey(keyDraft) }.disabled(keyDraft.isEmpty)
                    Button("Remove") {
                        model.setAPIKey("")
                        keyDraft = ""
                    }
                }
                Text(model.apiKeyPresent ? "A key is stored in the Keychain; it reaches the server only through its environment (never argv, config.json or logs)."
                     : "No key stored.")
                    .font(.caption).foregroundStyle(.secondary)
                FieldIssues(keys: ["network.api_key_enabled"])
                LabeledContent("CORS origins") {
                    StringListEditor(title: "CORS origins", items: $model.config.network.corsOrigins, max: 64, placeholder: "https://example.org")
                        .frame(maxWidth: 360)
                }
                FieldIssues(keys: ["network.cors_origins"])
                LabeledContent("Max request body (MB)") { IntField(title: "Max body MB", value: $model.config.network.maxBodyMB) }
                FieldIssues(keys: ["network.max_body_mb"])
                LabeledContent("Queue depth (requests waiting behind the active one)") {
                    Stepper(value: $model.config.network.queueDepth, in: 0...16) { Text("\(model.config.network.queueDepth)") }
                }
            }

            Section("Model names") {
                Toggle("Accept any model name (echoed back unchanged)", isOn: $model.config.model.acceptAnyModelName)
                LabeledContent("Aliases (canonical: nemochonk-nano)") {
                    StringListEditor(title: "Aliases", items: $model.config.model.aliases, max: 32, placeholder: "alias").frame(maxWidth: 360)
                }
                FieldIssues(keys: ["model.aliases"])
            }

            Section {
                DisclosureGroup("Engine knobs (reload to apply)", isExpanded: $engineOpen) {
                    EngineKnobs()
                }
            }

            Section("Server process") {
                LabeledContent("Engine path") {
                    HStack {
                        TextField("bundled (Contents/Helpers/nemo)", text: $model.config.app.enginePath)
                        Button("Choose…") { model.chooseEngine() }
                        Button("Clear") { model.config.app.enginePath = "" }
                    }
                }
                FieldIssues(keys: ["app.engine_path"])
                if let e = model.engine {
                    Text(verbatim: "Last start: \(e.url.path) (\(e.source.rawValue))" + (e.kernelsDir.map { ", kernels \($0)" } ?? ""))
                        .font(.caption).foregroundStyle(.secondary)
                }
                Toggle("Respect the dev real-run lock while loaded (~/nemo-engine/.realrun.lockdir)", isOn: $model.config.model.respectDevLock)
                if let d = model.devLockLine {
                    Text(verbatim: "Dev lock: \(d)").font(.caption).foregroundStyle(.secondary)
                }
                HStack {
                    Button("Scan for orphaned server") { Task { await model.scanForOrphan(userInitiated: true) } }
                    Text(verbatim: "server.lock: \((model.serverLock.url.path as NSString).abbreviatingWithTildeInPath)")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }

            Section("App") {
                Toggle("Start the server when the app launches", isOn: $model.config.app.startServerOnLaunch)
                Toggle("Launch at login (starts the server lazy: model unloaded)", isOn: $model.config.app.launchAtLogin)
                Text("Login item: \(model.launchAtLoginStatus)").font(.caption).foregroundStyle(.secondary)
                Picker("Engine log level", selection: $model.config.app.logLevel) {
                    ForEach(LogLevel.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                }
                LabeledContent("Keep engine logs (days)") {
                    Stepper(value: $model.config.app.logRetentionDays, in: 1...365) { Text("\(model.config.app.logRetentionDays)") }
                }
                Toggle("Log prompts (debug aid; not implemented by this server build)", isOn: $model.config.app.logPrompts)
            }

            UpdateSettingsSection()

            Section("Notifications") {
                Toggle("Unexpected exit / crash", isOn: $model.config.app.notifications.crash)
                Toggle("Load failure", isOn: $model.config.app.notifications.loadFailed)
                Toggle("Port in use", isOn: $model.config.app.notifications.portBusy)
                Toggle("Arena clamped by the memory guard", isOn: $model.config.app.notifications.clamped)
                Toggle("Idle / memory-pressure unload", isOn: $model.config.app.notifications.idleUnload)
            }

            Section("Files") {
                LabeledContent("config.json") {
                    Text(verbatim: model.store.url.path).font(.caption.monospaced()).textSelection(.enabled)
                }
                if let s = model.savedAt {
                    Text("Saved \(s.formatted(date: .omitted, time: .standard))").font(.caption).foregroundStyle(.secondary)
                }
                FieldIssues(keys: ["app.log_retention_days", "idle.minutes"])
            }
        }
        .formStyle(.grouped)
        .onAppear { keyDraft = "" }
    }

    private var lanBind: Binding<Bool> {
        Binding(get: { !Validator.isLoopback(model.config.network.host) },
                set: { model.config.network.host = $0 ? "0.0.0.0" : "127.0.0.1" })
    }
}

/// §4 "Advanced (collapsed, all reload)" knobs.
struct EngineKnobs: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        let a = $model.config.model.advanced
        Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 8) {
            GridRow { Text("I/O threads"); IntField(title: "I/O threads", value: a.ioThreads) }
            GridRow { Text("Prefetch"); Toggle("", isOn: a.prefetch).labelsHidden() }
            GridRow { Text("Prefetch depth (1–2)"); IntField(title: "Prefetch depth", value: a.prefetchDepth) }
            GridRow { Text("Prefetch width (0 = top-k per token)"); IntField(title: "Prefetch width", value: a.prefetchWidth) }
            GridRow { Text("Dense skip (classes kept exact)"); TextField("router,idx_k", text: a.denseSkip).frame(width: 160) }
            GridRow { Text("Dense warm threads"); IntField(title: "Dense warm threads", value: a.denseWarmThreads) }
            GridRow { Text("Resident at load"); Toggle("", isOn: a.residentAtLoad).labelsHidden() }
            GridRow {
                Text("Shuffle-wide dense")
                Picker("", selection: a.swDense) { ForEach(SwDense.allCases, id: \.self) { Text($0.rawValue).tag($0) } }
                    .labelsHidden().frame(width: 120)
            }
            GridRow { Text("MMA dense from N tokens (0 = off)"); IntField(title: "MMA dense", value: a.mmaDense) }
            GridRow { Text("MMA x as fp16 hi+lo"); Toggle("", isOn: a.mmaXs).labelsHidden() }
            GridRow { Text("Spec depth (0 = auto)"); IntField(title: "Spec depth", value: a.specDepth) }
            GridRow { Text("Lookup n-gram / min"); HStack { IntField(title: "Lookup n-gram", value: a.lookupNgram, width: 60); IntField(title: "Lookup min n-gram", value: a.lookupMinNgram, width: 60) } }
            GridRow { Text("MTP2 thresholds"); HStack { DoubleField(title: "MTP2 threshold", value: a.mtp2Thresh); DoubleField(title: "MTP2 q2 threshold", value: a.mtp2Q2Thresh) } }
            GridRow { Text("Arena snapshot file"); TextField("~/.cache/nemo-engine/arena-warmstart.bin", text: a.arenaWarmFile) }
            GridRow {
                Text("Restore hottest entries (%)")
                IntField(title: "Snapshot restore percentage", value: a.arenaRestorePct)
                    .help("Restore 0–100% of saved experts on load. The default is 50%. The arena keeps its full capacity.")
            }
            GridRow { Text("Snapshot interval (s)"); DoubleField(title: "Snapshot interval", value: a.arenaWarmInterval) }
            GridRow { Text("Kernels dir"); TextField("bundled Resources", text: a.kernelsDir) }
            GridRow { Text("Tokenizer (tekken.json)"); TextField("<weights>/tekken.json", text: a.tekken) }
            GridRow { Text("Stall factor"); DoubleField(title: "Stall factor", value: a.stallFactor) }
            GridRow {
                Text("Arena policy")
                Picker("", selection: a.arenaPolicy) { ForEach(ArenaPolicy.allCases, id: \.self) { Text($0.rawValue).tag($0) } }
            }
            GridRow { Text("SLRU protected share"); DoubleField(title: "SLRU protected share", value: a.arenaSlruProtected) }
            GridRow { Text("Prefill prefetch: min votes (0 = all)"); IntField(title: "Prefetch vote", value: a.prefetchVote) }
            GridRow { Text("… from forwards of N tokens"); IntField(title: "Prefetch vote min tokens", value: a.prefetchVoteMinN) }
            GridRow { Text("… top-B per layer (0 = no cap)"); IntField(title: "Prefetch top-B", value: a.prefetchTopB) }
            GridRow { Text("… read budget per layer (0 = off)"); IntField(title: "Prefetch read budget", value: a.prefetchBudget) }
            GridRow { Text("Prefetch first MoE layer"); Toggle("", isOn: a.prefetchFirstMoe).labelsHidden() }
            GridRow { Text("Demote unused prefetches"); Toggle("", isOn: a.demoteUnusedPrefetch).labelsHidden() }
            GridRow { Text("Cache-only MTP rows"); Toggle("", isOn: a.mtpAppendKvOnly).labelsHidden() }
            GridRow { Text("Long-prompt block, tokens (0 = off)"); IntField(title: "Prefill block", value: a.prefillBlock) }
            GridRow { Text("Fast expert math from N tokens (0 = off)"); IntField(title: "Fast expert math", value: a.mmaExperts) }
            GridRow { Text("Small-batch dense MMA from N tokens (0 = off)"); IntField(title: "Small-batch dense MMA", value: a.mmaDenseSmall) }
                .help("For long lookup drafts, try expert 5 and small-batch dense 6. Both can change logits and sampled output, including on short prompt tails. Auto speculation disables disk prefix persistence and spill.")
        }
        .padding(.vertical, 6)
        IssueRows(issues: model.issues.filter { $0.key.hasPrefix("model.advanced.") })
        Text(model.serverAlive && model.capabilities.p4
             ? "All knobs travel in config.json; this server applies them at the next model load."
             : "All knobs are saved in config.json. A server older than P4 reads only I/O threads, prefetch, depth, width and dense skip from it; the others reach it as `nemo serve` flags, so changing them needs a restart.")
            .font(.caption).foregroundStyle(.secondary)
    }
}
