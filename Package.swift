// swift-tools-version:6.0
import PackageDescription

let package = Package(
    name: "VoxType",
    platforms: [.macOS(.v14)],
    dependencies: [
        .package(url: "https://github.com/sindresorhus/KeyboardShortcuts", from: "1.10.0"),
        // 0.x API: pinned exactly (see Experiments/README.md). Building needs the Metal Toolchain
        // (xcodebuild -downloadComponent MetalToolchain).
        .package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.33.1"),
    ],
    targets: [
        .executableTarget(
            name: "VoxType",
            dependencies: ["KeyboardShortcuts", "VoxASR", "VoxOpenCC", "VoxLLM"],
            path: "Sources/VoxType"
        ),
        // Whisper on MLX (port of mlx_whisper + engine/server.py's post-processing), Qwen3-ASR (Qwen3/, adapted from
        // mlx-audio-swift, MIT) and the in-process engine.
        .target(
            name: "VoxASR",
            dependencies: [.product(name: "MLX", package: "mlx-swift"), .product(name: "MLXNN", package: "mlx-swift"),
                           .product(name: "MLXFFT", package: "mlx-swift"), "VoxOpenCC"],
            path: "Sources/VoxASR",
            exclude: ["Qwen3/NOTICE.md"],
            resources: [.copy("Resources")]
        ),
        // Simplified <-> Traditional (Taiwan) conversion, same dictionaries and algorithm as OpenCC 1.4.2.
        .target(
            name: "VoxOpenCC",
            path: "Sources/VoxOpenCC",
            exclude: ["NOTICE.md"],
            resources: [.copy("Dictionaries")]
        ),
        // LLM adapters (Bedrock, OpenAI Responses / Chat Completions, Anthropic Messages, Gemini), presets,
        // capability table, learned quirks, Keychain keys. No app dependencies (used by vxcheck and the tests too).
        .target(
            name: "VoxLLM",
            path: "Sources/VoxLLM"
        ),
        // Adapters against the local mock server (Tools/llm-mock/mock_server.py): request shapes, errors, quirks.
        .testTarget(
            name: "VoxLLMTests",
            dependencies: ["VoxLLM"],
            path: "Tests/VoxLLMTests"
        ),
        // Checks: fixture parity vs Python, long audio, OpenCC parity, memory / latency.
        .executableTarget(
            name: "vxcheck",
            dependencies: ["VoxASR", "VoxOpenCC", "VoxLLM"],
            path: "Tools/vxcheck"
        ),
    ],
    swiftLanguageModes: [.v5]
)
