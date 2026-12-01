// swift-tools-version: 5.9
import PackageDescription

#if os(macOS)
let recordingSources = ["LocalRecorder.swift"]
let recordingExclusions: [String] = []
#else
let recordingSources: [String] = []
let recordingExclusions = ["LocalRecorder.swift"]
#endif

let package = Package(
    name: "ScanHistory",
    platforms: [.macOS(.v14)],
    targets: [
        .target(name: "ScanHistory", path: "Scan",
                exclude: ["AirGrabController.swift", "AirGrabGesture.swift", "CaptureController.swift",
                          "CaptureView.swift", "L10n.swift", "ScanApp.swift", "SessionsView.swift",
                          "Info.plist", "Contents.json", "Assets.xcassets"] + recordingExclusions,
                sources: ["SessionDetailStore.swift", "ScanLocalization.swift"] + recordingSources),
        .testTarget(name: "ScanHistoryTests", dependencies: ["ScanHistory"], path: "Tests")
    ]
)
