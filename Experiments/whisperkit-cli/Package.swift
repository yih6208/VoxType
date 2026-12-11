// swift-tools-version: 5.10
import PackageDescription

let package = Package(
    name: "wkbench",
    platforms: [.macOS(.v14)],
    dependencies: [.package(path: "../vendor/WhisperKit")],
    targets: [.executableTarget(name: "wkbench", dependencies: [.product(name: "WhisperKit", package: "WhisperKit")])]
)
