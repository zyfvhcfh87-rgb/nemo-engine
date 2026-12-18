import NemoKit
import SwiftUI

/// Logs tab (design §6): tail of stderr + server log events, level filter, search, Reveal in
/// Finder. Plain text only (`Text(verbatim:)`): log lines may carry model output (§8).
struct LogsView: View {
    @Environment(AppModel.self) private var model
    @State private var minLevel: LogEntry.Level = .info
    @State private var search = ""
    @State private var follow = true

    var body: some View {
        let lines = model.logs.filtered(minLevel: minLevel, search: search)
        VStack(spacing: 0) {
            HStack {
                Picker("Level", selection: $minLevel) {
                    ForEach(LogEntry.Level.allCases, id: \.self) { Text($0.name + "+").tag($0) }
                }
                .pickerStyle(.segmented)
                .frame(width: 280)
                TextField("Search", text: $search).textFieldStyle(.roundedBorder).frame(maxWidth: 220)
                Toggle("Follow", isOn: $follow)
                Spacer()
                Button("Copy") { Clipboard.copy(lines.map(\.text).joined(separator: "\n")) }
                Button("Clear") { model.clearLogs() }
                Button("Reveal in Finder") { model.revealLogs() }
            }
            .padding(10)
            Divider()
            ScrollViewReader { proxy in
                List(lines) { e in
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        Text(verbatim: e.date.formatted(date: .omitted, time: .standard))
                            .foregroundStyle(.secondary)
                        Text(verbatim: e.level.name.uppercased())
                            .foregroundStyle(e.level >= .error ? .red : e.level == .warn ? .orange : .secondary)
                            .frame(width: 44, alignment: .leading)
                        Text(verbatim: e.text).textSelection(.enabled)
                    }
                    .font(.system(.caption, design: .monospaced))
                    .id(e.id)
                }
                .onChange(of: lines.last?.id) { _, id in
                    if follow, let id { proxy.scrollTo(id, anchor: .bottom) }
                }
            }
            if let u = model.logFileURL {
                Divider()
                Text(verbatim: "Engine log: \(u.path)").font(.caption).foregroundStyle(.secondary).padding(6)
                    .textSelection(.enabled)
            }
        }
    }
}
