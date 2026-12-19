import AppKit
import NemoKit
import SwiftUI

/// The menu-bar popover (design §1 "Menu-bar popover"): status line, port, the two base URLs
/// with copy buttons, Start/Stop/Restart, Load/Unload, reasoning effort, context preset, idle
/// countdown, Open Window, Quit.
struct MenuContent: View {
    @Environment(AppModel.self) private var model
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        @Bindable var model = model
        VStack(alignment: .leading, spacing: 10) {
            OrphanBanner(compact: true)
            StateLine()
            if case .error(let f) = model.phase {
                Text(verbatim: f.message).font(.caption).foregroundStyle(.secondary).lineLimit(4)
            }
            Text("Port \(String(model.port))").font(.callout).foregroundStyle(.secondary)
            URLRow(title: "OpenAI", url: model.openAIURL)
            URLRow(title: "Anthropic", url: model.anthropicURL)
            ServerActions(compact: true)
            PendingBanner()
            Divider()
            Picker("Reasoning effort", selection: $model.config.reasoning.default) {
                ForEach(Effort.allCases, id: \.self) { Text($0.rawValue).tag($0) }
            }
            .pickerStyle(.segmented)
            Picker("Context", selection: contextBinding) {
                ForEach(ContextPreset.all) { Text($0.label).tag($0.tokens) }
                if !ContextPreset.all.contains(where: { $0.tokens == model.config.model.ctx }) {
                    Text(ContextPreset.label(for: model.config.model.ctx)).tag(model.config.model.ctx)
                }
            }
            if let b = model.updates.badge {
                Button {
                    showUpdates()
                } label: {
                    Label(b, systemImage: "arrow.down.circle.fill")
                }
                .buttonStyle(.borderless)
                .help("Open the update sheet")
            }
            if let r = model.toast {
                HStack {
                    Text(verbatim: r).font(.caption).foregroundStyle(.orange).lineLimit(3)
                    Spacer()
                    Button("OK") { model.toast = nil }.buttonStyle(.borderless)
                }
            }
            Divider()
            HStack(spacing: 6) {
                Text(verbatim: model.bundleVersion).font(.caption2).foregroundStyle(.tertiary).lineLimit(1)
                if model.updates.isDevBuild { DevBuildBadge() }
                Spacer()
                Button("Check for Updates…") { showUpdates() }.buttonStyle(.borderless).font(.caption)
            }
            HStack {
                Button("Open Window") {
                    openWindow(id: "main")
                    DockPolicy.windowOpened()
                }
                .keyboardShortcut("o")
                Spacer()
                Button("Quit") { NSApp.terminate(nil) }.keyboardShortcut("q")
            }
        }
        .padding(14)
        .frame(width: 380)
    }

    /// The sheet lives on the main window: open it, then check.
    private func showUpdates() {
        openWindow(id: "main")
        DockPolicy.windowOpened()
        model.updates.check(.manual)
    }

    private var contextBinding: Binding<Int> {
        Binding(get: { model.config.model.ctx }, set: { model.config.model.ctx = $0 })
    }
}
