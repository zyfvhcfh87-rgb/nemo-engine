import NemoKit
import SwiftUI

/// Clients tab (design §6/§7): one card per client, rendered from the live port / model id /
/// context / key, with Copy and a "Test" button that sends a 1-token request.
struct ClientsView: View {
    @Environment(AppModel.self) private var model
    @State private var includeKey = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                HStack {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("OpenAI base URL: \(model.openAIURL)    Anthropic base URL: \(model.anthropicURL)")
                            .font(.callout).textSelection(.enabled)
                        Text("Snippets follow the live port and context window (\(model.snippetContext.ctx.formatted()) tokens). Before P2 (tools, Anthropic API) agents can only hold plain conversations; prefer streaming and long timeouts — a cold long prompt takes minutes.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    Spacer()
                }
                if model.config.network.apiKeyEnabled {
                    Toggle("Include the real API key in the snippets (otherwise \(SnippetContext.keyPlaceholder))", isOn: $includeKey)
                }
                ForEach(cards) { c in ClientCardView(card: c) }
            }
            .padding(20)
        }
    }

    private var cards: [ClientCard] {
        var ctx = model.snippetContext
        if model.config.network.apiKeyEnabled, includeKey, let k = model.readAPIKey() { ctx.token = k }
        return Snippets.cards(ctx)
    }
}

struct ClientCardView: View {
    @Environment(AppModel.self) private var model
    let card: ClientCard
    @State private var result: TestResult?
    @State private var testing = false

    var body: some View {
        GroupBox {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text(card.title).font(.title3.bold())
                    Text("\(card.api) · tools: \(card.needsTools)").foregroundStyle(.secondary)
                    Spacer()
                    Button {
                        testing = true
                        Task {
                            result = await model.test(card.test)
                            testing = false
                        }
                    } label: {
                        if testing { ProgressView().controlSize(.small) } else { Label("Test", systemImage: "play.circle") }
                    }
                    .disabled(testing || !model.serverAlive)
                    .help("Send a 1-token request the way this client would")
                }
                ForEach(card.notes, id: \.self) { Text(verbatim: "• " + $0).font(.caption).foregroundStyle(.secondary) }
                if let r = result {
                    Label {
                        Text(verbatim: "\(r.ok ? "OK" : "Failed") · HTTP \(r.httpStatus) · \(Int(r.latencyMs)) ms · \(r.message)")
                            .font(.caption)
                    } icon: {
                        Image(systemName: r.ok ? "checkmark.circle.fill" : "xmark.octagon.fill").foregroundStyle(r.ok ? .green : .red)
                    }
                }
                ForEach(card.files) { f in
                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Text(verbatim: f.path).font(.caption.monospaced()).foregroundStyle(.secondary)
                            Spacer()
                            CopyButton(text: f.text)
                        }
                        ScrollView(.horizontal) {
                            Text(verbatim: f.text)
                                .font(.system(.caption, design: .monospaced))
                                .textSelection(.enabled)
                                .padding(8)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                        .background(Color.secondary.opacity(0.08), in: RoundedRectangle(cornerRadius: 6))
                    }
                }
            }
            .padding(6)
        }
    }
}
