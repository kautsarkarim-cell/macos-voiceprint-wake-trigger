#!/usr/bin/env bash
set -euo pipefail

# Build both the native macOS Accessibility trigger CLI (bin/ax_trigger)
# and the native Menu Bar bundle (build/VoiceTrigger.app) with ad-hoc signing.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
APP_BUNDLE="$PROJECT_DIR/build/VoiceTrigger.app"
MACOS_DIR="$APP_BUNDLE/Contents/MacOS"
RESOURCES_DIR="$APP_BUNDLE/Contents/Resources"
PLIST_FILE="$APP_BUNDLE/Contents/Info.plist"

mkdir -p "$PROJECT_DIR/bin"
echo "[build] Compiling bin/ax_trigger..."
swiftc -O \
  "$PROJECT_DIR/macos/ax_trigger.swift" \
  -o "$PROJECT_DIR/bin/ax_trigger" \
  -framework AppKit \
  -framework ApplicationServices

rm -rf "$APP_BUNDLE"
mkdir -p "$MACOS_DIR" "$RESOURCES_DIR"

cat > "$PLIST_FILE" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleExecutable</key>
    <string>VoiceTrigger</string>
    <key>CFBundleIdentifier</key>
    <string>com.local.macos-voiceprint-wake-trigger</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>VoiceTrigger</string>
    <key>CFBundleDisplayName</key>
    <string>VoiceTrigger</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>1.0.0</string>
    <key>CFBundleVersion</key>
    <string>1</string>
    <key>LSMinimumSystemVersion</key>
    <string>13.0</string>
    <key>LSUIElement</key>
    <true/>
    <key>NSMicrophoneUsageDescription</key>
    <string>VoiceTrigger requires local microphone access to detect wake words and verify your on-device voiceprint. No audio ever leaves your Mac.</string>
</dict>
</plist>
EOF

# Inject local project directory safely at build time (never hardcoded in source)
plutil -insert VoiceTriggerProjectDir -string "$PROJECT_DIR" "$PLIST_FILE"

echo "[build] Compiling VoiceTrigger.app..."
swiftc -O \
  "$PROJECT_DIR/macos/VoiceTriggerMenuBar.swift" \
  -o "$MACOS_DIR/VoiceTrigger" \
  -framework Cocoa \
  -framework AVFoundation \
  -framework ApplicationServices

echo "[sign] Applying ad-hoc codesign to VoiceTrigger.app..."
codesign --force --deep --sign - "$APP_BUNDLE"

echo "[ok] Built: $PROJECT_DIR/bin/ax_trigger"
echo "[ok] Built: $APP_BUNDLE"
