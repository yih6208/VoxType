#!/bin/bash
# Build VoxType.app into dist/.  Usage: scripts/build_app.sh [--install | --dev]
#   VOXTYPE_BUNDLE_ID  bundle id (default io.github.yih6208.voxtype; set your own reverse-DNS id, e.g. io.github.<you>.voxtype)
#   --install  copy to ~/Applications and launch it
#   --dev      build "dist/VoxType Dev.app" (bundle id $VOXTYPE_BUNDLE_ID.dev, data in
#              ~/Library/Application Support/VoxType Dev and ~/Library/Logs/VoxType Dev, no global shortcuts):
#              runs next to the installed app without touching it; drive it with scripts/hud_test.sh --dev
# Needs Xcode's Metal Toolchain for MLX (once: xcodebuild -downloadComponent MetalToolchain).
set -euo pipefail
cd "$(dirname "$0")/.."
DEV=0; [ "${1:-}" = "--dev" ] && DEV=1
BASE_ID=${VOXTYPE_BUNDLE_ID:-io.github.yih6208.voxtype}
if [ $DEV = 1 ]; then
  NAME="VoxType Dev"; BUNDLE_ID=$BASE_ID.dev; EXE=VoxTypeDev
  EXTRA="<key>VoxTypeDataName</key><string>VoxType Dev</string><key>VoxTypeDevBuild</key><true/>"
else
  NAME=VoxType; BUNDLE_ID=$BASE_ID; EXE=VoxType; EXTRA=""
fi
APP="dist/$NAME.app"
# Map the checkout path out of the binary (C/C++ __FILE__ strings, Swift #file), so no home directory / user name
# ends up in a distributed build.
PREFIX_MAP=(-Xcc "-ffile-prefix-map=$PWD/=" -Xcxx "-ffile-prefix-map=$PWD/=" -Xswiftc -file-prefix-map -Xswiftc "$PWD/=")
swift build -c release --product VoxType "${PREFIX_MAP[@]}"
BIN=$(swift build -c release --show-bin-path "${PREFIX_MAP[@]}")

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN/VoxType" "$APP/Contents/MacOS/$EXE"
# SwiftPM resource bundles: KeyboardShortcuts localisation, mlx-swift_Cmlx (default.metallib, the MLX GPU kernels),
# VoxType_VoxASR (tokenizer, mel filters), VoxType_VoxOpenCC (dictionaries). Bundle.module and MLX look in
# Contents/Resources.
for b in "$BIN"/*.bundle; do [ -e "$b" ] && cp -R "$b" "$APP/Contents/Resources/"; done
for need in mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib VoxType_VoxASR.bundle VoxType_VoxOpenCC.bundle; do
  [ -e "$APP/Contents/Resources/$need" ] || { echo "error: $need missing from $APP (Metal Toolchain installed?)"; exit 1; }
done
# MLX's prebuilt kernels with MLX's own flags (-fno-fast-math): same numerics as Python mlx (see build_metallib.sh)
scripts/build_metallib.sh "$APP/Contents/Resources/mlx-swift_Cmlx.bundle"

cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleIdentifier</key><string>$BUNDLE_ID</string>
  <key>CFBundleName</key><string>$NAME</string>
  <key>CFBundleDisplayName</key><string>$NAME</string>
  <key>CFBundleExecutable</key><string>$EXE</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>0.5.5</string>
  <key>CFBundleVersion</key><string>$(date +%Y%m%d%H%M)</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>LSUIElement</key><true/>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSMicrophoneUsageDescription</key><string>VoxType uses the microphone to turn your speech into text. Audio is processed only on this Mac.</string>
  <key>CFBundleDevelopmentRegion</key><string>en</string>
  <key>CFBundleLocalizations</key><array><string>en</string></array>
  $EXTRA
</dict></plist>
PLIST

# Stable signature keeps macOS privacy grants (Accessibility) across rebuilds.
# scripts/make_signing_cert.sh creates the "VoxType Local Signing" identity once.
IDENTITY="VoxType Local Signing"
if [ "${VOXTYPE_ADHOC:-0}" != 1 ] && security find-certificate -c "$IDENTITY" >/dev/null 2>&1; then
  codesign --force --deep --sign "$IDENTITY" "$APP"
else
  echo "note: signing ad-hoc (Accessibility must be re-granted after each rebuild)"
  codesign --force --deep --sign - "$APP"
fi
# English UI everywhere, including the KeyboardShortcuts recorder (it follows the app language).
defaults write "$BUNDLE_ID" AppleLanguages -array en
echo "built $APP"

if [ "${1:-}" = "--install" ]; then
  pkill -x VoxType 2>/dev/null || true
  mkdir -p ~/Applications
  rm -rf ~/Applications/VoxType.app
  cp -R "$APP" ~/Applications/
  open ~/Applications/VoxType.app
  echo "installed ~/Applications/VoxType.app"
fi
