import AppKit
import NemoKit
import SwiftUI

/// Shared bits: copy buttons, URL rows, inline validation, the state card and pending banners.

enum Clipboard {
    @MainActor static func copy(_ s: String) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(s, forType: .string)
    }
}

struct CopyButton: View {
    let text: String
    var label = "Copy"
    @State private var copied = false

    var body: some View {
        Button {
            Clipboard.copy(text)
            copied = true
            Task {
                try? await Task.sleep(nanoseconds: 1_200_000_000)
                copied = false
            }
        } label: {
            Label(copied ? "Copied" : label, systemImage: copied ? "checkmark" : "doc.on.doc")
        }
        .help("Copy to the clipboard")
        .accessibilityLabel(copied ? "Copied" : "\(label): \(text)")
    }
}

struct URLRow: View {
    let title: String
    let url: String

    var body: some View {
        HStack {
            Text(title).frame(width: 82, alignment: .leading).foregroundStyle(.secondary)
            Text(verbatim: url).font(.system(.body, design: .monospaced)).textSelection(.enabled)
            Spacer()
            CopyButton(text: url).labelStyle(.iconOnly).buttonStyle(.borderless)
        }
        .accessibilityElement(children: .combine)
    }
}

/// Inline issues under a field (errors red with an icon, warnings orange with another icon).
struct IssueRows: View {
    let issues: [ValidationIssue]

    var body: some View {
        ForEach(issues) { i in
            Label {
                Text(verbatim: i.message).font(.callout)
            } icon: {
                Image(systemName: i.severity == .error ? "xmark.octagon.fill" : "exclamationmark.triangle.fill")
                    .foregroundStyle(i.severity == .error ? .red : .orange)
            }
            .accessibilityLabel("\(i.severity == .error ? "Error" : "Warning"): \(i.message)")
        }
    }
}

struct FieldIssues: View {
    @Environment(AppModel.self) private var model
    let keys: [String]

    var body: some View {
        IssueRows(issues: model.issues.filter { keys.contains($0.key) } + serverErrors)
    }

    private var serverErrors: [ValidationIssue] {
        model.applyErrors.filter { keys.contains($0.key) }.map { ValidationIssue(key: $0.key, severity: .error, message: "Server: " + $0.message) }
    }
}

/// "Reload to apply" / "Restart to apply" (design §4 tiers).
struct PendingBanner: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        if !model.pendingReload.isEmpty && model.serverAlive {
            HStack {
                Image(systemName: "arrow.clockwise.circle")
                Text("Reload to apply: \(model.pendingReload.joined(separator: ", ")) (model reload ~6 s, prompt cache lost)")
                    .font(.callout)
                Spacer()
                Button("Reload") { model.reloadToApply() }
            }
            .padding(8)
            .background(.yellow.opacity(0.15), in: RoundedRectangle(cornerRadius: 6))
        }
        if !model.pendingRestart.isEmpty && model.serverAlive {
            HStack {
                Image(systemName: "power.circle")
                Text("Restart to apply: \(model.pendingRestart.joined(separator: ", "))").font(.callout)
                Spacer()
                Button("Restart") { model.applyRestart() }
            }
            .padding(8)
            .background(.yellow.opacity(0.15), in: RoundedRectangle(cornerRadius: 6))
        }
    }
}

/// Start / Stop / Load / … for the current state (design §1 "Actions").
struct ServerActions: View {
    @Environment(AppModel.self) private var model
    var compact = false

    var body: some View {
        HStack {
            switch model.phase {
            case .stopped:
                Button("Start") { model.start() }.keyboardShortcut(compact ? nil : KeyboardShortcut("r", modifiers: .command))
            case .starting, .loading:
                Button("Stop") { Task { await model.stop() } }
            case .unloaded:
                Button("Load") { model.load() }
                Button("Stop") { Task { await model.stop() } }
            case .ready:
                Button("Unload") { model.unload() }
                Button("Restart") { model.restart() }
                Button("Stop") { Task { await model.stop() } }
            case .busy:
                Button("Cancel request") { model.cancelRequest() }
                Button("Stop") { Task { await model.stop() } }
            case .unloading, .stopping:
                ProgressView().controlSize(.small)
            case .error(let f):
                Button(f.fix.rawValue) { model.performFix(f.fix) }.buttonStyle(.borderedProminent)
                if f.fix != .retry && f.fix != .restart { Button("Retry") { model.performFix(.retry) } }
                if f.fix != .showLog { Button("Show log") { model.performFix(.showLog) } }
                if model.serverAlive {
                    Button("Stop") { Task { await model.stop() } }   // failed load: the server still listens
                } else {
                    Button("Dismiss") { model.dismissError() }
                }
            }
        }
    }
}

/// The state line with glyph, load progress and idle countdown.
struct StateLine: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        TimelineView(.periodic(from: .now, by: 1)) { ctx in
            HStack(spacing: 8) {
                Image(systemName: model.phase.symbol)
                    .foregroundStyle(color)
                    .imageScale(.large)
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 2) {
                    Text(verbatim: line(now: ctx.date)).font(.headline).lineLimit(3)
                    if let p = model.loadProgress(now: ctx.date) {
                        ProgressView(value: p).frame(maxWidth: 220)
                            .accessibilityLabel("Loading progress")
                    }
                    if model.unresponsive {
                        Text("Server not responding (pid alive)").font(.caption).foregroundStyle(.orange)
                    }
                }
            }
            .accessibilityElement(children: .combine)
        }
    }

    private func line(now: Date) -> String { model.statusLine(now: now) }

    private var color: Color {
        switch model.phase {
        case .ready, .busy: return .green
        case .error: return .red
        case .loading, .starting, .unloading, .stopping: return .orange
        case .unloaded: return .blue
        case .stopped: return .secondary
        }
    }
}

/// "A NemoEngine server is already running (pid N, port P)" with Adopt / Stop it (server.lock; design §6).
struct OrphanBanner: View {
    @Environment(AppModel.self) private var model
    var compact = false

    var body: some View {
        if let v = model.orphan {
            VStack(alignment: .leading, spacing: 6) {
                switch v {
                case .alive(let o):
                    Label {
                        Text(verbatim: "A NemoEngine server is already running (pid \(o.pid), port \(String(o.port)), \(o.state))")
                            .font(compact ? .callout : .body)
                    } icon: {
                        Image(systemName: "server.rack")
                    }
                    if let n = o.note {
                        Text(verbatim: "Cannot adopt: \(n)").font(.caption).foregroundStyle(.secondary)
                    }
                    HStack {
                        Button("Adopt") { model.adoptOrphan() }
                            .disabled(!o.adoptable || model.orphanBusy)
                            .help("Supervise it like a server this app started (Quit stops it)")
                        Button("Stop it") { model.stopOrphan() }.disabled(model.orphanBusy)
                        Button("Dismiss") { model.dismissOrphan() }.disabled(model.orphanBusy)
                        if model.orphanBusy { ProgressView().controlSize(.small) }
                    }
                case .unresponsive(let i, let why):
                    Label {
                        Text(verbatim: "A NemoEngine server (pid \(i.pid), port \(String(i.port))) holds server.lock but does not respond")
                            .font(compact ? .callout : .body)
                    } icon: {
                        Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
                    }
                    Text(verbatim: why).font(.caption).foregroundStyle(.secondary).lineLimit(3)
                    HStack {
                        Button("Stop it") { model.stopOrphan() }.disabled(model.orphanBusy)
                        Button("Dismiss") { model.dismissOrphan() }.disabled(model.orphanBusy)
                        if model.orphanBusy { ProgressView().controlSize(.small) }
                    }
                default:
                    EmptyView()
                }
            }
            .padding(8)
            .background(.blue.opacity(0.10), in: RoundedRectangle(cornerRadius: 6))
            .accessibilityElement(children: .contain)
        }
    }
}

/// A numeric text field bound to an Int.
struct IntField: View {
    let title: String
    @Binding var value: Int
    var width: CGFloat = 90

    var body: some View {
        TextField(title, value: $value, format: .number.grouping(.never))
            .frame(width: width)
            .multilineTextAlignment(.trailing)
            .accessibilityLabel(title)
    }
}

struct DoubleField: View {
    let title: String
    @Binding var value: Double
    var width: CGFloat = 80

    var body: some View {
        TextField(title, value: $value, format: .number.precision(.fractionLength(0...4)))
            .frame(width: width)
            .multilineTextAlignment(.trailing)
            .accessibilityLabel(title)
    }
}

/// Edits a list of strings (stop strings, CORS origins, aliases).
struct StringListEditor: View {
    let title: String
    @Binding var items: [String]
    var max: Int = 64
    var placeholder = "value"
    @State private var draft = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            ForEach(Array(items.enumerated()), id: \.offset) { i, s in
                HStack {
                    Text(verbatim: s.debugDescription).font(.system(.body, design: .monospaced))
                    Spacer()
                    Button {
                        items.remove(at: i)
                    } label: {
                        Image(systemName: "minus.circle")
                    }
                    .buttonStyle(.borderless)
                    .accessibilityLabel("Remove \(s)")
                }
            }
            HStack {
                TextField(placeholder, text: $draft).onSubmit(add)
                Button("Add", action: add).disabled(draft.isEmpty || items.count >= max)
            }
            Text("\(items.count) of at most \(max)").font(.caption).foregroundStyle(.secondary)
        }
        .accessibilityLabel(title)
    }

    private func add() {
        guard !draft.isEmpty, items.count < max else { return }
        items.append(draft.replacingOccurrences(of: "\\n", with: "\n"))
        draft = ""
    }
}
