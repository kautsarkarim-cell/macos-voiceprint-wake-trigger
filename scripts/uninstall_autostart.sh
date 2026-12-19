#!/usr/bin/env bash
set -euo pipefail

PLIST_PATH="$HOME/Library/LaunchAgents/com.local.macos-voiceprint-wake-trigger.plist"
DEST_APP="$HOME/Applications/VoiceTrigger.app"

osascript -e 'tell application id "com.local.macos-voiceprint-wake-trigger" to quit' 2>/dev/null || true
pkill -u "$(id -u)" -f "VoiceTrigger.app/Contents/MacOS/VoiceTrigger" 2>/dev/null || true
launchctl bootout "gui/$(id -u)" "$PLIST_PATH" 2>/dev/null || true
rm -f "$PLIST_PATH"
rm -rf "$DEST_APP"

echo "[ok] VoiceTrigger.app and LaunchAgent removed."
