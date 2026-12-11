#!/bin/bash
# Build dist/VoxType-<version>.dmg: VoxType.app + an Applications shortcut (drag to install).
#   scripts/make_dmg.sh            build the app (scripts/build_app.sh) and package it
#   scripts/make_dmg.sh --no-build package the existing dist/VoxType.app
#
# Signing
#   default: whatever build_app.sh used (local "VoxType Local Signing" identity or ad-hoc). Other Macs will warn
#            ("cannot verify the developer"): open it once with right-click → Open, or
#            xattr -dr com.apple.quarantine /Applications/VoxType.app
#   Developer ID + notarization (no warning), needs an Apple Developer Program membership:
#     export VOXTYPE_DEVELOPER_ID="Developer ID Application: Your Name (TEAMID)"
#     xcrun notarytool store-credentials voxtype-notary --apple-id you@example.com --team-id TEAMID   # once
#     export VOXTYPE_NOTARY_PROFILE=voxtype-notary
#     scripts/make_dmg.sh
set -euo pipefail
cd "$(dirname "$0")/.."
[ "${1:-}" = "--no-build" ] || scripts/build_app.sh
APP=dist/VoxType.app
[ -d "$APP" ] || { echo "error: $APP missing (run scripts/build_app.sh)"; exit 1; }
VER=$(/usr/libexec/PlistBuddy -c "Print CFBundleShortVersionString" "$APP/Contents/Info.plist")
DMG=dist/VoxType-$VER.dmg

if [ -n "${VOXTYPE_DEVELOPER_ID:-}" ]; then
  echo "signing with $VOXTYPE_DEVELOPER_ID (hardened runtime)"
  # nested code first (resource bundles carry no code, the executable is signed with the app)
  codesign --force --options runtime --timestamp --entitlements scripts/VoxType.entitlements \
           --sign "$VOXTYPE_DEVELOPER_ID" "$APP"
  codesign --verify --deep --strict --verbose=2 "$APP"
fi

STAGE=$(mktemp -d); trap 'rm -rf "$STAGE"' EXIT
cp -R "$APP" "$STAGE/"
ln -s /Applications "$STAGE/Applications"
cat > "$STAGE/Read me first.txt" <<TXT
VoxType $VER

1. Drag VoxType into Applications.
2. First launch: if macOS says it cannot verify the developer, right-click VoxType in Applications → Open → Open
   (only needed once), or run:  xattr -dr com.apple.quarantine /Applications/VoxType.app
3. Allow the microphone and Accessibility (System Settings → Privacy & Security → Accessibility; used to paste the text).
4. The speech model (Breeze-ASR-25 Q8, about 1.6 GB) is downloaded from huggingface.co on first launch.
Requirements: macOS 14 or later, Apple Silicon.
TXT
rm -f "$DMG"
hdiutil create -volname "VoxType $VER" -srcfolder "$STAGE" -ov -format UDZO -fs HFS+ "$DMG" >/dev/null

if [ -n "${VOXTYPE_DEVELOPER_ID:-}" ]; then
  codesign --force --timestamp --sign "$VOXTYPE_DEVELOPER_ID" "$DMG"
  if [ -n "${VOXTYPE_NOTARY_PROFILE:-}" ]; then
    xcrun notarytool submit "$DMG" --keychain-profile "$VOXTYPE_NOTARY_PROFILE" --wait
    xcrun stapler staple "$DMG"
  else
    echo "note: VOXTYPE_NOTARY_PROFILE not set, the DMG is signed but not notarized"
  fi
fi
echo "built $DMG ($(du -h "$DMG" | cut -f1))"
