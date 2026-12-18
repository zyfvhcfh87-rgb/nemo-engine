// swift-tools-version: 6.0
// NemoEngine macOS app (docs/design-gui-app.md §6). No third-party packages, no .xcodeproj:
// `swift build --package-path gui`, `swift test --package-path gui`, `open gui/Package.swift` for Xcode.
// scripts/build_gui.sh assembles build/NemoEngine.app from the release products.
import PackageDescription

let package = Package(
    name: "NemoEngine",
    platforms: [.macOS(.v15)],
    products: [
        .executable(name: "NemoEngine", targets: ["NemoEngineApp"]),
        .executable(name: "nemo-gui-smoke", targets: ["NemoSmoke"]),
        .library(name: "NemoKit", targets: ["NemoKit"]),
    ],
    targets: [
        // Everything testable without a display: config, validation, memory math, argv, process
        // supervision, admin client, client snippets, Keychain.
        .target(name: "NemoKit", path: "Sources/NemoKit"),
        // SwiftUI menu-bar extra + main window.
        .executableTarget(name: "NemoEngineApp", dependencies: ["NemoKit"], path: "Sources/NemoEngineApp"),
        // Headless smoke (tests/gui_smoke.sh): ServerProcess + AdminClient against `nemo serve` on a
        // SYNTHETIC model (build/diag_synth). Never pointed at real weights.
        .executableTarget(name: "NemoSmoke", dependencies: ["NemoKit"], path: "Sources/NemoSmoke"),
        .testTarget(name: "NemoKitTests", dependencies: ["NemoKit"], path: "Tests/NemoKitTests"),
    ]
)
