// swift-tools-version: 5.10
// Links the static whisper.cpp build from ../vendor/whisper.cpp/build (see ../whispercpp/convert.sh).
import PackageDescription
import Foundation

let wc = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("../vendor/whisper.cpp").standardized.path
let package = Package(
    name: "wcbench",
    platforms: [.macOS(.v14)],
    targets: [
        .systemLibrary(name: "CWhisper", path: "Sources/CWhisper"),
        .executableTarget(
            name: "wcbench", dependencies: ["CWhisper"],
            swiftSettings: [.unsafeFlags(["-Xcc", "-I\(wc)/include", "-Xcc", "-I\(wc)/ggml/include"])],
            linkerSettings: [.unsafeFlags([
                "-L\(wc)/build/src", "-L\(wc)/build/ggml/src", "-L\(wc)/build/ggml/src/ggml-metal", "-L\(wc)/build/ggml/src/ggml-blas",
                "-lwhisper", "-lggml", "-lggml-base", "-lggml-cpu", "-lggml-metal", "-lggml-blas", "-lc++",
                "-framework", "Metal", "-framework", "MetalKit", "-framework", "Accelerate", "-framework", "Foundation"])]
        )
    ]
)
