import NemoKit
import SwiftUI

enum Tab: String, CaseIterable, Identifiable {
    case dashboard, model, sampling, clients, logs, advanced
    var id: String { rawValue }
    var title: String { rawValue.capitalized }
    var symbol: String {
        switch self {
        case .dashboard: return "gauge.with.dots.needle.33percent"
        case .model: return "cpu"
        case .sampling: return "slider.horizontal.3"
        case .clients: return "terminal"
        case .logs: return "doc.plaintext"
        case .advanced: return "gearshape.2"
        }
    }
}

/// Main window: sidebar of tabs (design §1 "Window tabs").
struct MainWindow: View {
    @Environment(AppModel.self) private var model
    @State private var tab: Tab? = .dashboard

    var body: some View {
        @Bindable var updates = model.updates
        NavigationSplitView {
            List(Tab.allCases, selection: $tab) { t in
                Label(t.title, systemImage: t.symbol).tag(t)
            }
            .navigationSplitViewColumnWidth(min: 150, ideal: 170)
            .safeAreaInset(edge: .bottom) {
                HStack(spacing: 6) {
                    Image(systemName: model.phase.symbol).accessibilityHidden(true)
                    Text(verbatim: model.phase.name)
                }
                .font(.caption)
                .foregroundStyle(.secondary)
                .padding(8)
                .accessibilityElement(children: .combine)
                .accessibilityLabel(model.phase.accessibilityLabel)
            }
        } detail: {
            Group {
                switch tab ?? .dashboard {
                case .dashboard: DashboardView()
                case .model: ModelView()
                case .sampling: SamplingView()
                case .clients: ClientsView()
                case .logs: LogsView()
                case .advanced: AdvancedView()
                }
            }
            .navigationTitle((tab ?? .dashboard).title)
        }
        .onReceive(NotificationCenter.default.publisher(for: .nemoShowTab)) { n in
            if let s = n.object as? String, let t = Tab(rawValue: s) { tab = t }
        }
        .sheet(isPresented: $updates.showSheet) {
            UpdateSheet().environment(model)
                .interactiveDismissDisabled(model.updates.running)
        }
    }
}

/// Dashboard (design §1/§6): state card, URLs with copy, memory bar vs RAM (dense / arena / KV /
/// other), the live / last request, counters.
struct DashboardView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        Form {
            Section {
                OrphanBanner()
                StateLine()
                if case .error(let f) = model.phase {
                    Text(verbatim: f.message).foregroundStyle(.secondary).textSelection(.enabled)
                }
                ServerActions()
                PendingBanner()
                if let a = model.adoptedInfo {
                    LabeledContent("Adopted server") {
                        Text(verbatim: "pid \(a.pid)" + (a.version.map { " · \($0)" } ?? "")
                             + (a.startedAt.map { " · started \($0.formatted(date: .abbreviated, time: .shortened))" } ?? ""))
                    }
                }
                if let idle = model.idleSummary() {
                    TimelineView(.periodic(from: .now, by: 1)) { ctx in
                        LabeledContent("Idle unload", value: model.idleSummary(now: ctx.date) ?? idle)
                    }
                }
                if let d = model.devLockLine {
                    LabeledContent("Dev real-run lock", value: d)
                }
                if let e = model.configLoadError {
                    Label { Text(verbatim: e) } icon: { Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange) }
                }
                if let t = model.toast {
                    HStack {
                        Text(verbatim: t).foregroundStyle(.orange)
                        Spacer()
                        Button("Dismiss") { model.toast = nil }
                    }
                }
            } header: {
                Text("Server")
            }

            Section("Endpoints") {
                URLRow(title: "OpenAI", url: model.openAIURL)
                URLRow(title: "Anthropic", url: model.anthropicURL)
                LabeledContent("Model id", value: "nemochonk-nano (+ \(model.config.model.aliases.joined(separator: ", ")))")
                if model.config.network.apiKeyEnabled {
                    LabeledContent("Auth", value: "API key required (Bearer or x-api-key)")
                }
            }

            Section("Memory") {
                MemoryBarView(bar: memoryBar, caption: memoryCaption)
                if model.status?.memory?.arenaClamped == true {
                    Label("Arena clamped by the engine's memory guard to \(Format.gib(model.status?.memory?.arenaCapacity ?? 0))",
                          systemImage: "exclamationmark.triangle.fill")
                }
            }

            Section("Requests") {
                if case .busy(let b) = model.phase {
                    LabeledContent("Now", value: b.line)
                    if b.cachedTokens > 0 { LabeledContent("Cached prefix", value: "\(b.cachedTokens.formatted()) tok") }
                }
                if let r = model.lastRequest {
                    LabeledContent("Last request", value: "\(r.finish) · \(r.id)")
                    LabeledContent("Prompt / cached / generated",
                                   value: "\(r.promptTokens.formatted()) / \(r.cachedTokens.formatted()) / \(r.generated.formatted()) tok")
                    LabeledContent("TTFT · decode", value: String(format: "%.0f ms · %.1f tok/s", r.ttftMs, r.decodeTokS))
                    if let e = r.error { Text(verbatim: e).foregroundStyle(.secondary) }
                } else {
                    Text("No request yet").foregroundStyle(.secondary)
                }
                if let t = model.status?.totals {
                    LabeledContent("Totals", value: "\(t.requests) requests · \(t.generatedTokens.formatted()) tokens · \(t.errors) errors")
                }
                if let q = model.status?.queue, q.depth > 0 { LabeledContent("Queue", value: "\(q.depth) of \(q.max)") }
            }

            Section("Updates") {
                UpdateRows()
            }

            Section("About") {
                LabeledContent("App", value: model.bundleVersion)
                if let s = model.status {
                    LabeledContent("Server build", value: s.build ?? "?")
                    LabeledContent("PID · uptime", value: "\(s.pid ?? 0) · \(Format.countdown(Double(s.uptimeS ?? 0)))")
                    if let m = s.model, m.loaded {
                        LabeledContent("Model",
                                       value: "ctx \((m.ctx ?? 0).formatted()) · \(m.backend ?? "?") · spec \(m.spec ?? "off")"
                                           + (m.loadMs.map { String(format: " · loaded in %.1f s", $0 / 1000) } ?? ""))
                        if let w = m.warm, w.ok == true { LabeledContent("Warm start", value: "\(w.restored ?? 0) experts restored") }
                    }
                }
                if let e = model.engine { LabeledContent("Engine", value: "\(e.url.path) (\(e.source.rawValue))") }
                HStack {
                    Spacer()
                    Button("Scan for orphaned server") { Task { await model.scanForOrphan(userInitiated: true) } }
                        .help("Look for a server left running by an earlier app instance (server.lock)")
                }
            }
        }
        .formStyle(.grouped)
    }

    private var memoryBar: MemoryBar {
        if let m = model.status?.memory, model.phase.isModelLoaded { return MemoryBar(status: m) }
        return MemoryBar(estimate: model.estimate)
    }

    private var memoryCaption: String {
        if model.status?.memory != nil, model.phase.isModelLoaded {
            let fp = model.status?.memory?.footprint ?? 0
            return "Live: footprint \(Format.gb(fp)) of \(Format.gb(memoryBar.totalBytes)) RAM"
        }
        let e = model.estimate
        return "Planned (before load): \(Format.gib(e.plannedSetBytes)) = \(Format.percent(e.plannedFraction, digits: 1)) of RAM"
    }
}

/// Horizontal stacked bar + a text legend (sizes in words, so not colour-only).
struct MemoryBarView: View {
    let bar: MemoryBar
    let caption: String

    private let colors: [String: Color] = ["dense": .blue, "arena": .purple, "KV": .teal, "other": .gray]

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            GeometryReader { g in
                HStack(spacing: 1) {
                    ForEach(bar.segments) { s in
                        Rectangle().fill(colors[s.name] ?? .gray)
                            .frame(width: max(0, g.size.width * CGFloat(Double(s.bytes) / Double(max(1, bar.totalBytes)))))
                    }
                    Spacer(minLength: 0)
                }
                .background(Color.secondary.opacity(0.12))
                .clipShape(RoundedRectangle(cornerRadius: 4))
            }
            .frame(height: 16)
            .accessibilityHidden(true)
            HStack(spacing: 14) {
                ForEach(bar.segments) { s in
                    HStack(spacing: 4) {
                        RoundedRectangle(cornerRadius: 2).fill(colors[s.name] ?? .gray).frame(width: 10, height: 10)
                            .accessibilityHidden(true)
                        Text("\(s.name) \(Format.gib(s.bytes))").font(.caption)
                    }
                }
            }
            Text(verbatim: caption).font(.caption).foregroundStyle(.secondary)
        }
        .accessibilityElement(children: .combine)
    }
}
