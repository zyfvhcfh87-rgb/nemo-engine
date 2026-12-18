import NemoKit
import SwiftUI

/// Sampling tab (design §6): temperature / top-p / min-p sliders with numeric fields, seed, max
/// tokens default, stop strings, reasoning effort + policy + exposure + history, "force server
/// sampling". All live: they apply to the next request (PUT /admin/config).
struct SamplingView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        Form {
            Section {
                SliderRow(title: "Temperature", value: $model.config.gen.temperature, range: 0...2, step: 0.05,
                          note: "0 = greedy")
                FieldIssues(keys: ["gen.temperature"])
                SliderRow(title: "Top-p", value: $model.config.gen.topP, range: 0.01...1, step: 0.01, note: "(0, 1]")
                FieldIssues(keys: ["gen.top_p"])
                SliderRow(title: "Min-p", value: $model.config.gen.minP, range: 0...0.5, step: 0.005, note: "[0, 1)")
                FieldIssues(keys: ["gen.min_p"])
                Toggle("Random seed per request", isOn: randomSeed)
                if model.config.gen.seed != nil {
                    LabeledContent("Seed") {
                        TextField("Seed", value: seedValue, format: .number.grouping(.never)).frame(width: 160)
                    }
                }
                FieldIssues(keys: ["gen.seed"])
                LabeledContent("Default max tokens") {
                    IntField(title: "Default max tokens", value: $model.config.gen.maxTokensDefault)
                }
                FieldIssues(keys: ["gen.max_tokens_default"])
            } header: {
                Text("Defaults")
            } footer: {
                Text("Requests may override these unless server sampling is forced below.").font(.caption)
            }

            Section("Stop strings") {
                StringListEditor(title: "Stop strings", items: $model.config.gen.stop, max: 8, placeholder: "stop string (\\n for a newline)")
                FieldIssues(keys: ["gen.stop"])
            }

            Section("Policy") {
                Toggle("Force server sampling (ignore the client's temperature / top-p / min-p / seed)", isOn: forceSampling)
            }

            Section("Reasoning") {
                Picker("Default effort", selection: $model.config.reasoning.default) {
                    ForEach(Effort.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                }
                .pickerStyle(.segmented)
                Toggle("Force the default effort (ignore the client's reasoning_effort)", isOn: forceEffort)
                Picker("Expose reasoning", selection: $model.config.reasoning.expose) {
                    Text("separate (reasoning_content)").tag(Expose.separate)
                    Text("inline (<think>…</think> in content)").tag(Expose.inline)
                    Text("hidden").tag(Expose.hidden)
                }
                Picker("History", selection: $model.config.reasoning.history) {
                    Text("splice — re-insert the server's own reasoning (prefix-cache hit)").tag(History.splice)
                    Text("verbatim — render what the client sends").tag(History.verbatim)
                }
                Text("The model cannot switch thinking off; the template only knows low / high / max.")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
        .formStyle(.grouped)
    }

    private var randomSeed: Binding<Bool> {
        Binding(get: { model.config.gen.seed == nil }, set: { model.config.gen.seed = $0 ? nil : 1234 })
    }
    private var seedValue: Binding<Int64> {
        Binding(get: { model.config.gen.seed ?? 0 }, set: { model.config.gen.seed = max(0, $0) })
    }
    private var forceSampling: Binding<Bool> {
        Binding(get: { model.config.gen.samplingPolicy == .force }, set: { model.config.gen.samplingPolicy = $0 ? .force : .client })
    }
    private var forceEffort: Binding<Bool> {
        Binding(get: { model.config.reasoning.policy == .force }, set: { model.config.reasoning.policy = $0 ? .force : .client })
    }
}

struct SliderRow: View {
    let title: String
    @Binding var value: Double
    let range: ClosedRange<Double>
    let step: Double
    var note = ""

    var body: some View {
        LabeledContent {
            HStack {
                Slider(value: $value, in: range, step: step).frame(minWidth: 180)
                    .accessibilityLabel(title)
                    .accessibilityValue(String(format: "%.3f", value))
                DoubleField(title: title, value: $value)
            }
        } label: {
            VStack(alignment: .leading) {
                Text(title)
                if !note.isEmpty { Text(note).font(.caption).foregroundStyle(.secondary) }
            }
        }
    }
}
