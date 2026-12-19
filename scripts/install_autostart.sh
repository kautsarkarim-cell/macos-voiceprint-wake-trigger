#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SRC_APP="$PROJECT_DIR/build/VoiceTrigger.app"
DEST_DIR="$HOME/Applications"
DEST_APP="$DEST_DIR/VoiceTrigger.app"
PLIST_PATH="$HOME/Library/LaunchAgents/com.local.macos-voiceprint-wake-trigger.plist"
LOG_DIR="$PROJECT_DIR/logs"

if [[ ! -d "$SRC_APP" ]]; then
  bash "$SCRIPT_DIR/build_app.sh"
fi

osascript -e 'tell application id "com.local.macos-voiceprint-wake-trigger" to quit' 2>/dev/null || true
pkill -u "$(id -u)" -f "VoiceTrigger.app/Contents/MacOS/VoiceTrigger" 2>/dev/null || true
sleep 0.5

mkdir -p "$DEST_DIR" "$HOME/Library/LaunchAgents" "$LOG_DIR"
chmod 700 "$LOG_DIR"
rm -rf "$DEST_APP"
ditto "$SRC_APP" "$DEST_APP"

# Write static XML skeleton, then inject local paths safely via plutil (immune to XML injection)
cat > "$PLIST_PATH" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.local.macos-voiceprint-wake-trigger</string>
    <key>ProgramArguments</key>
    <array>
        <string>/usr/bin/open</string>
        <string>-a</string>
        <string>PLACEHOLDER_APP</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>StandardOutPath</key>
    <string>PLACEHOLDER_OUT</string>
    <key>StandardErrorPath</key>
    <string>PLACEHOLDER_ERR</string>
</dict>
</plist>
EOF

plutil -replace ProgramArguments.2 -string "$DEST_APP" "$PLIST_PATH"
plutil -replace StandardOutPath -string "$LOG_DIR/launchagent.out.log" "$PLIST_PATH"
plutil -replace StandardErrorPath -string "$LOG_DIR/launchagent.err.log" "$PLIST_PATH"
plutil -lint "$PLIST_PATH" >/dev/null

launchctl bootout "gui/$(id -u)" "$PLIST_PATH" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$PLIST_PATH"

echo "[ok] Installed VoiceTrigger.app to: $DEST_APP"
echo "[ok] Auto-start LaunchAgent active: $PLIST_PATH"
