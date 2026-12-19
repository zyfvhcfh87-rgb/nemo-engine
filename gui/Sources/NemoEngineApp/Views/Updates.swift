import AppKit
import NemoKit
import SwiftUI

/// §11 update UI: the dev-build badge, the Dashboard "Updates" rows, the Settings section and the
/// sheet (update info, Update & Restart / Rebuild & Restart / Later / Skip this version, the
/// streamed build log with Cancel, inline errors).

/// "dev build" capsule (channel main / dirty tree / no release version). Text, not colour alone.
struct DevBuildBadge: View {
    var body: some View {
        Text("dev build")
            .font(.caption2.weight(.semibold))
            .padding(.horizontal, 6)
            .padding(.vertical, 1)
            .background(.orange.opacity(0.18), in: Capsule())
            .foregroundStyle(.orange)
            .help("This build follows main (or was built from a modified tree); updates are commits on main")
            .accessibilityLabel("Development build")
    }
}

/// Dashboard rows: version + commit + dev badge, the update badge, "Check for Updates".
struct UpdateRows: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        let u = model.updates
        LabeledContent("Version") {
            HStack(spacing: 6) {
                Text(verbatim: u.versionLine).textSelection(.enabled)
                if u.isDevBuild { DevBuildBadge() }
            }
        }
        if let b = u.badge {
            HStack {
                Label { Text(verbatim: b) } icon: { Image(systemName: "arrow.down.circle.fill").foregroundStyle(.blue) }
                Spacer()
                Button("Details…") { u.check(.manual) }   // opens the sheet, re-checks, reads the checkout
            }
            .accessibilityElement(children: .combine)
        }
        HStack {
            if u.checking {
                ProgressView().controlSize(.small)
                Text("Checking for updates…").foregroundStyle(.secondary)
            } else if let l = u.lastCheckedLine {
                Text(verbatim: l).font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            Button("Check for Updates") { u.check(.manual) }.disabled(u.running)
        }
        if !u.build.isSourceBuild {
            Text("This build cannot update itself (not built from a source checkout).").font(.caption).foregroundStyle(.secondary)
        }
    }
}

/// Settings → Updates (`app.updates.*`).
struct UpdateSettingsSection: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        Section("Updates") {
            Picker("Check automatically", selection: $model.config.app.updates.check) {
                Text("Off").tag(UpdateCheckMode.off)
                Text("On launch").tag(UpdateCheckMode.launch)
                Text("Daily").tag(UpdateCheckMode.daily)
            }
            Picker("Channel", selection: $model.config.app.updates.channel) {
                Text("main (commits; source builds)").tag(UpdateChannel.main)
                Text("releases (tagged releases)").tag(UpdateChannel.releases)
            }
            Text(model.config.app.updates.channel == .main
                 ? "Compares this build's commit with main on GitHub. A cheap GET to api.github.com, no telemetry; failures are silent unless you check by hand."
                 : "Compares this version with the latest GitHub release. No releases are published yet; installing a release bundle is not part of this version — builds update from their source checkout.")
                .font(.caption).foregroundStyle(.secondary)
            Toggle("Download updates automatically", isOn: $model.config.app.updates.autoDownload)
            Text("Not used in this version: a source checkout has nothing to pre-download (Update & Restart pulls and builds).")
                .font(.caption).foregroundStyle(.secondary)
            LabeledContent("Skipped update") {
                HStack {
                    Text(verbatim: model.config.app.updates.skippedVersion.map { $0.count == 40 ? String($0.prefix(7)) : $0 } ?? "none")
                        .font(.body.monospaced())
                    Button("Clear") { model.updates.clearSkip() }.disabled(model.config.app.updates.skippedVersion == nil)
                }
            }
            FieldIssues(keys: ["app.updates.check", "app.updates.channel", "app.updates.auto_download", "app.updates.skipped_version"])
            LabeledContent("Source checkout") {
                Text(verbatim: model.updates.build.isSourceBuild
                     ? (model.updates.build.sourceRoot as NSString).abbreviatingWithTildeInPath
                     : "none — this build cannot update itself")
                    .font(.caption.monospaced()).textSelection(.enabled)
            }
        }
    }
}

/// The update sheet ("Check for Updates…", the badge's "Details…").
struct UpdateSheet: View {
    @Environment(AppModel.self) private var model
    @State private var confirm: InstallMode?

    var body: some View {
        let u = model.updates
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .firstTextBaseline) {
                Image(systemName: "arrow.down.circle").font(.title2).accessibilityHidden(true)
                Text("Software Update").font(.title2.weight(.semibold))
                Spacer()
                if u.isDevBuild { DevBuildBadge() }
            }
            LabeledContent("This app", value: u.versionLine)

            if u.checking {
                HStack { ProgressView().controlSize(.small); Text("Checking GitHub…") }
            } else if let m = u.message {
                Text(verbatim: m).fixedSize(horizontal: false, vertical: true)
            }
            if let i = u.available { UpdateInfoView(info: i, skipped: u.currentSkipped) }

            Divider()
            SourceStateView()
            if u.running || u.outcome != nil || u.log.lines.count > 0 { InstallProgressView() }
            buttons
        }
        .padding(20)
        .frame(width: 600)
        .frame(minHeight: 260)
        .confirmationDialog(confirmTitle, isPresented: confirmShown, titleVisibility: .visible) {
            Button(confirm == .rebuild ? "Rebuild & Restart" : "Update & Restart") {
                if let m = confirm { u.install(m) }
                confirm = nil
            }
            Button("Cancel", role: .cancel) { confirm = nil }
        } message: {
            Text(confirmMessage)
        }
    }

    @ViewBuilder private var buttons: some View {
        let u = model.updates
        HStack {
            if u.running {
                Text(verbatim: u.stage?.label ?? "Working…").foregroundStyle(.secondary)
                Spacer()
                Button("Cancel", role: .cancel) { u.cancelInstall() }
                    .help("Stops the pull / build; this app keeps running and the server comes back as it was")
            } else {
                if u.available != nil {
                    if u.currentSkipped {
                        Button("Clear skip") { u.clearSkip() }
                    } else {
                        Button("Skip this version") { u.skipCurrent() }
                            .help("Hide this update's badge and notification until a newer one appears")
                    }
                }
                Spacer()
                Button("Check Again") { u.check(.manual) }.disabled(u.checking)
                Button("Later") { u.showSheet = false }.keyboardShortcut(.cancelAction)
                if u.canRebuild {
                    Button("Rebuild & Restart") { confirm = .rebuild }
                }
                if u.canUpdate {
                    Button("Update & Restart") { confirm = .update }
                        .keyboardShortcut(.defaultAction)
                        .buttonStyle(.borderedProminent)
                }
            }
        }
    }

    private var confirmShown: Binding<Bool> {
        Binding(get: { confirm != nil }, set: { if !$0 { confirm = nil } })
    }

    private var confirmTitle: String { confirm == .rebuild ? "Rebuild and restart NemoEngine?" : "Update and restart NemoEngine?" }

    private var confirmMessage: String {
        let u = model.updates
        var steps: [String] = []
        if model.serverAlive {
            steps.append(model.phase.isModelLoaded
                         ? "stop the server (the warm-start snapshot is saved; the model loads again after the relaunch)"
                         : "stop the server (it starts again, unloaded, after the relaunch)")
        }
        if confirm == .update, let p = u.eligibility?.plan {
            steps.append("pull \(p.behind) commit\(p.behind == 1 ? "" : "s") (git pull --ff-only origin main)")
        }
        steps.append("run scripts/build_gui.sh (several minutes)")
        steps.append("open the rebuilt app and quit this one")
        return "In \((u.build.sourceRoot as NSString).abbreviatingWithTildeInPath): " + steps.joined(separator: ", ")
            + ". If the build fails, this app keeps running."
    }
}

/// The available update: commit / version, behind count, date, commit titles or release notes.
struct UpdateInfoView: View {
    let info: UpdateInfo
    let skipped: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Label {
                Text(verbatim: info.summary).font(.headline)
            } icon: {
                Image(systemName: "arrow.down.circle.fill").foregroundStyle(.blue)
            }
            HStack(spacing: 12) {
                Text(verbatim: info.kind == .commit ? "main at \(info.displayKey)" : "release \(info.key)").font(.callout.monospaced())
                if let d = info.date { Text(d.formatted(date: .abbreviated, time: .shortened)).font(.callout).foregroundStyle(.secondary) }
                if let a = info.aheadBy, a > 0 {
                    Text("this build has \(a) commit\(a == 1 ? "" : "s") not on main").font(.callout).foregroundStyle(.orange)
                }
                if skipped { Text("skipped").font(.callout).foregroundStyle(.secondary) }
            }
            if let n = info.assetName {
                Text(verbatim: n + (info.assetSize.map { " · " + Format.gb($0) } ?? "") + " (release bundles are not installed by this version)")
                    .font(.caption).foregroundStyle(.secondary)
            }
            let lines = info.commitTitles.isEmpty ? (info.kind == .commit ? [info.headline].compactMap { $0 } : []) : info.commitTitles
            if !lines.isEmpty || (info.kind == .release && info.notes != nil) {
                ScrollView {
                    VStack(alignment: .leading, spacing: 2) {
                        if info.kind == .release, let notes = info.notes {
                            Text(verbatim: notes).font(.callout).textSelection(.enabled)
                        } else {
                            ForEach(Array(lines.enumerated()), id: \.offset) { _, t in
                                Text(verbatim: "• " + t).font(.callout).lineLimit(1).truncationMode(.tail)
                            }
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
                .frame(maxHeight: 120)
            }
            if let url = info.htmlURL, let u = URL(string: url), HostAllowlist().allows(u) {
                Link("View on GitHub", destination: u).font(.callout)
            }
        }
    }
}

/// What Update & Restart would do with the source checkout (or why it cannot).
struct SourceStateView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        let u = model.updates
        if u.checkingEligibility {
            HStack { ProgressView().controlSize(.small); Text("Checking the source checkout (git fetch origin main)…") }
        } else if let e = u.eligibility, !u.running {
            Label {
                VStack(alignment: .leading, spacing: 2) {
                    Text(verbatim: e.message).fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
                    if let p = e.plan {
                        Text(verbatim: "Source: \((p.root as NSString).abbreviatingWithTildeInPath)").font(.caption).foregroundStyle(.secondary)
                    }
                }
            } icon: {
                Image(systemName: icon(e)).foregroundStyle(color(e))
            }
        } else if !u.build.isSourceBuild {
            Label("This build cannot update itself: it was not built from a source checkout. Build NemoEngine from a clone of \(CanonicalRepo.webURL) with scripts/build_gui.sh.",
                  systemImage: "info.circle")
        }
    }

    private func icon(_ e: SourceEligibility) -> String {
        switch e {
        case .behind: return "arrow.down.circle"
        case .upToDate(_, let r): return r ? "hammer" : "checkmark.circle"
        case .refused: return "hand.raised"
        case .failed: return "exclamationmark.triangle"
        case .unavailable: return "info.circle"
        }
    }

    private func color(_ e: SourceEligibility) -> Color {
        switch e {
        case .behind: return .blue
        case .upToDate: return .green
        case .refused: return .orange
        case .failed: return .red
        case .unavailable: return .secondary
        }
    }
}

/// Stage line + streamed build log (plain text, auto-scrolls) + the outcome.
struct InstallProgressView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        let u = model.updates
        VStack(alignment: .leading, spacing: 6) {
            if u.running {
                HStack {
                    ProgressView().controlSize(.small)
                    Text(verbatim: u.stage?.label ?? "Working…").font(.headline)
                    if let s = u.log.step { Text(verbatim: "· " + s).font(.caption).foregroundStyle(.secondary).lineLimit(1) }
                }
            }
            if let o = u.outcome { OutcomeView(outcome: o) }
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 0) {
                        ForEach(Array(u.log.tail(600).enumerated()), id: \.offset) { i, l in
                            Text(verbatim: l)
                                .font(.caption.monospaced())
                                .foregroundStyle(BuildLog.classify(l) == .error ? .red : .primary)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .id(i)
                        }
                    }
                    .textSelection(.enabled)
                }
                .frame(height: 200)
                .background(Color.secondary.opacity(0.08), in: RoundedRectangle(cornerRadius: 6))
                .onChange(of: u.log.lines.count) {
                    proxy.scrollTo(min(600, u.log.lines.count) - 1, anchor: .bottom)
                }
            }
            .accessibilityLabel("Build log")
        }
    }
}

struct OutcomeView: View {
    let outcome: InstallOutcome

    var body: some View {
        switch outcome {
        case .relaunched(_, let c):
            Label("Built \(c). Relaunching…", systemImage: "checkmark.circle.fill").foregroundStyle(.green)
        case .refused(let m):
            Label { Text(verbatim: m) } icon: { Image(systemName: "hand.raised").foregroundStyle(.orange) }
        case .cancelled(let rebuild):
            Label(rebuild ? "Cancelled. The checkout is pulled but not built: Rebuild & Restart finishes the update."
                          : "Cancelled. Nothing changed.", systemImage: "xmark.circle")
        case .failed(let stage, let m, let tail, _):
            VStack(alignment: .leading, spacing: 4) {
                Label { Text(verbatim: m).fixedSize(horizontal: false, vertical: true) } icon: {
                    Image(systemName: "xmark.octagon.fill").foregroundStyle(.red)
                }
                .accessibilityLabel("Update failed while \(stage.label): \(m)")
                if !tail.isEmpty, stage != .building {
                    Text(verbatim: tail.suffix(6).joined(separator: "\n")).font(.caption.monospaced()).foregroundStyle(.secondary)
                }
            }
        }
    }
}
