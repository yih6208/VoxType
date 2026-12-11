// swift-tools-version:5.9
// Qwen3-ASR with mlx-audio-swift (MLXAudioSTT, Experiments/vendor/mlx-audio-swift, not in git): latency / memory / text
// in a Swift process like the app's in-process VoxASR.  swift build -c release
import PackageDescription
let package = Package(
    name: "qwen-swift-bench",
    platforms: [.macOS(.v14)],
    dependencies: [.package(path: "../../vendor/mlx-audio-swift")],
    targets: [.executableTarget(name: "qwbench", dependencies: [
        .product(name: "MLXAudioSTT", package: "mlx-audio-swift"),
        .product(name: "MLXAudioCore", package: "mlx-audio-swift")])]
)
