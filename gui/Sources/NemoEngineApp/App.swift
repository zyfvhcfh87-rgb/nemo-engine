import AppKit
import NemoKit
import SwiftUI

/// NemoEngine.app (design §1, §6): a menu-bar extra that is always present plus one main window
/// opened from it. `LSUIElement` keeps the Dock icon hidden; it appears only while the window is
/// open. Quitting stops the server gracefully (§10.4).
@main
struct NemoEngineApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @State private var model: AppModel

    init() {
        // tests/gui_smoke.sh: one update check without any UI, JSON on stdout, exit
        if UpdateDiagnostic.requested(CommandLine.arguments) { DiagnosticMode.runAndExit() }
        // §11 relaunch after Update & Restart: wait for the old instance to quit first
        if let old = RelaunchArgs.parentPid(CommandLine.arguments) { RelaunchArgs.waitForExit(pid: old) }
        SingleInstance.enforce()
        let m = AppModel()
        _model = State(initialValue: m)
        AppDelegate.model = m
    }

    var body: some Scene {
        MenuBarExtra {
            MenuContent()
                .environment(model)
        } label: {
            MenuBarLabel(model: model)
        }
        .menuBarExtraStyle(.window)

        Window("NemoEngine", id: "main") {
            MainWindow()
                .environment(model)
                .frame(minWidth: 760, minHeight: 560)
                .onAppear { DockPolicy.windowOpened() }
                .onDisappear { DockPolicy.windowClosed() }
        }
        .defaultSize(width: 940, height: 700)
        .windowResizability(.contentMinSize)
        .commands {
            CommandGroup(replacing: .newItem) {}
            CommandGroup(after: .appInfo) {
                Button("Check for Updates…") { model.updates.check(.manual) }
                    .keyboardShortcut("u", modifiers: [.command])
            }
            CommandMenu("Server") {
                Button("Start") { model.start() }.disabled(model.serverAlive)
                Button("Stop") { Task { await model.stop() } }.disabled(!model.serverAlive)
                Button("Restart") { model.restart() }.disabled(!model.serverAlive)
                Divider()
                Button("Load Model") { model.load() }.disabled(!canLoad)
                Button("Unload Model") { model.unload() }.disabled(!model.phase.isModelLoaded)
                Divider()
                Button("Scan for Orphaned Server") { Task { await model.scanForOrphan(userInitiated: true) } }
            }
        }
    }

    private var canLoad: Bool {
        switch model.phase {
        case .unloaded: return true
        case .error: return model.serverAlive   // a failed load: the server still listens
        default: return false
        }
    }
}

/// The status glyph: a different SF Symbol per state (never colour alone) + a VoiceOver label;
/// busy pulses unless Reduce Motion is on.
struct MenuBarLabel: View {
    let model: AppModel
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        let phase = model.phase
        HStack(spacing: 3) {
            if case .busy(let b) = phase, !reduceMotion {
                Image(systemName: phase.symbol).symbolEffect(.pulse, options: .repeating)
                if b.tokS > 0 { Text(String(format: "%.0f", b.tokS)).monospacedDigit() }
            } else {
                Image(systemName: phase.symbol)
            }
            if model.unresponsive { Image(systemName: "questionmark.circle") }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(model.unresponsive ? phase.accessibilityLabel + " (server not responding)" : phase.accessibilityLabel)
    }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    static var model: AppModel?
    private var quitting = false

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)
        // §1: a login launch starts the server lazy (listening, model unloaded)
        let ev = NSAppleEventManager.shared().currentAppleEvent
        let login = ev?.eventID == kAEOpenApplication
            && ev?.paramDescriptor(forKeyword: keyAEPropData)?.enumCodeValue == keyAELaunchedAsLogInItem
        Self.model?.didFinishLaunching(launchedAtLogin: login)
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard let m = Self.model, m.serverAlive || m.updates.running, !quitting else { return .terminateNow }
        quitting = true
        Task { @MainActor in
            await m.updates.cancelForQuit()   // a running build is killed (its process group)
            await m.shutdownForQuit()   // SIGTERM → snapshot save → exit 0 (SIGKILL after 10 s)
            NSApp.reply(toApplicationShouldTerminate: true)
        }
        return .terminateLater
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { false }
}

/// `NemoEngine --update-check-json …` (UpdateDiagnostic): the check runs before any UI exists; the result
/// is one JSON line on stdout. Used by tests/gui_smoke.sh against a local HTTP fixture.
enum DiagnosticMode {
    private final class Box: @unchecked Sendable { var out = ("", Int32(0)) }

    static func runAndExit() -> Never {
        let box = Box()
        let done = DispatchSemaphore(value: 0)
        let args = CommandLine.arguments
        Task.detached {
            box.out = await UpdateDiagnostic.run(arguments: args, build: .main)
            done.signal()
        }
        done.wait()
        print(box.out.0)
        fflush(stdout)
        exit(box.out.1)
    }
}

/// One app instance (design §6): a second launch activates the first and exits before it could
/// spawn a second server.
enum SingleInstance {
    @MainActor static func enforce() {
        guard let id = Bundle.main.bundleIdentifier else { return }
        let me = ProcessInfo.processInfo.processIdentifier
        if let other = NSRunningApplication.runningApplications(withBundleIdentifier: id).first(where: { $0.processIdentifier != me }) {
            other.activate()
            exit(0)
        }
    }
}

/// Dock icon only while the main window is open (LSUIElement app).
enum DockPolicy {
    @MainActor static func windowOpened() {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate()
    }
    @MainActor static func windowClosed() {
        NSApp.setActivationPolicy(.accessory)
    }
}
