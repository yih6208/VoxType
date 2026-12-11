// swift-tools-version: 5.10
import PackageDescription

let package = Package(
    name: "MLXWhisper",
    platforms: [.macOS(.v14)],
    products: [.library(name: "MLXWhisper", targets: ["MLXWhisper"])],
    dependencies: [.package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.33.0")],
    targets: [
        .target(name: "MLXWhisper", dependencies: [.product(name: "MLX", package: "mlx-swift"), .product(name: "MLXNN", package: "mlx-swift"),
                                                   .product(name: "MLXFFT", package: "mlx-swift")],
                resources: [.copy("Resources")]),
        .executableTarget(name: "mwbench", dependencies: ["MLXWhisper"]),
    ]
)
