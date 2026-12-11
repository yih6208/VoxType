#!/bin/bash
# Rebuild mlx-swift's default.metallib with MLX's own Metal flags (-fno-fast-math, as mlx's CMake and the Python
# wheel build it). SwiftPM compiles mlx-swift's 14 .metal files with the Metal compiler defaults (fast math on), which
# made LayerNorm / softmax etc. differ in the last bit from Python mlx and the transcripts differ on near-ties
# (1/274 items); with this metallib the encoder output, logits and all 274 fixture transcripts + uncertain spans are
# bit-identical to mlx-whisper (Experiments/eval/tensor_parity.py). The JIT kernels (matmul, quantized, ...) are
# compiled at run time by MLX itself and were already identical.
#   scripts/build_metallib.sh BUNDLE    e.g. "dist/VoxType.app/Contents/Resources/mlx-swift_Cmlx.bundle"
#                                         or .build/out/Products/Release/mlx-swift_Cmlx.bundle (vxcheck)
set -euo pipefail
cd "$(dirname "$0")/.."
BUNDLE=${1:?bundle}
SRC=.build/checkouts/mlx-swift/Source/Cmlx/mlx-generated/metal
[ -d "$SRC" ] || { echo "error: $SRC missing (swift package resolve)"; exit 1; }
DEST="$BUNDLE/Contents/Resources/default.metallib"
[ -f "$DEST" ] || { echo "error: $DEST missing"; exit 1; }
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
pids=()
for f in $(find "$SRC" -name "*.metal"); do
  n=$(basename "$f" .metal)
  xcrun -sdk macosx metal -x metal -Wall -Wextra -fno-fast-math -Wno-c++17-extensions -Wno-c++20-extensions \
    -Wmetal-addr-spaces -mmacosx-version-min=14.0 -c "$f" -I "$SRC" -o "$TMP/$n.air" 2>"$TMP/$n.log" &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || { cat "$TMP"/*.log; echo "error: metal compile failed"; exit 1; }; done
n=$(ls "$TMP"/*.air | wc -l | tr -d ' ')
xcrun -sdk macosx metallib "$TMP"/*.air -o "$TMP/default.metallib"
cp "$TMP/default.metallib" "$DEST"
echo "default.metallib: $n kernels files, -fno-fast-math -> $DEST"
