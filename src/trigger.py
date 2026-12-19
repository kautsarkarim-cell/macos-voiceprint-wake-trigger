"""macOS native trigger dispatcher (Apple Shortcuts, AXUIElement app control, and mute toggle)."""
from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

from src.config import PROJECT_ROOT, VALID_TRIGGER_MODES, load_config

AX_TRIGGER_BIN = PROJECT_ROOT / "bin" / "ax_trigger"
MACOS_AFPLAY = "/usr/bin/afplay"
MACOS_OPEN = "/usr/bin/open"
MACOS_SHORTCUTS = "/usr/bin/shortcuts"

ALLOWED_SYSTEM_SOUNDS: frozenset[str] = frozenset(
    {"Basso", "Blow", "Bottle", "Frog", "Funk", "Glass", "Hero", "Morse", "Ping", "Pop", "Purr", "Sosumi", "Submarine", "Tink"}
)


def validate_sound_name(sound_name: str) -> str:
    if sound_name not in ALLOWED_SYSTEM_SOUNDS:
        raise ValueError(
            f"Unsupported macOS sound '{sound_name}'. Allowed: {', '.join(sorted(ALLOWED_SYSTEM_SOUNDS))}"
        )
    return sound_name


def validate_safe_arg(label: str, value: str, disallow_parent_ref: bool = False) -> str:
    cleaned = value.strip()
    if cleaned.startswith("-"):
        raise ValueError(f"{label} must not start with '-' (got {value!r})")
    if "\x00" in cleaned or "\n" in cleaned or "\r" in cleaned:
        raise ValueError(f"{label} contains forbidden control characters")
    if disallow_parent_ref and ".." in Path(cleaned).parts:
        raise ValueError(f"{label} must not contain '..' path segments")
    return cleaned


def play_sound(sound_name: str = "Ping") -> None:
    safe_name = validate_sound_name(sound_name)
    sound_path = Path("/System/Library/Sounds") / f"{safe_name}.aiff"
    if not sound_path.is_file() or not Path(MACOS_AFPLAY).is_file():
        return
    try:
        subprocess.Popen(
            [MACOS_AFPLAY, str(sound_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        pass


def _ensure_app_open(target_app_path: str) -> None:
    safe_path = validate_safe_arg("target_app_path", target_app_path, disallow_parent_ref=True)
    if not safe_path or not Path(MACOS_OPEN).is_file():
        return
    try:
        subprocess.run([MACOS_OPEN, "-a", safe_path], check=False, timeout=5)
    except (subprocess.TimeoutExpired, OSError):
        pass


def _run_ax_trigger(*extra_args: str, timeout: float = 8.0) -> subprocess.CompletedProcess[str]:
    if not AX_TRIGGER_BIN.is_file():
        raise FileNotFoundError(
            f"Native Swift trigger binary missing: {AX_TRIGGER_BIN}. "
            "Run 'bash scripts/build_app.sh' on macOS first."
        )
    return subprocess.run(
        [str(AX_TRIGGER_BIN), *extra_args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def trigger_action(
    mode: str = "shortcut",
    shortcut_name: str = "Run Assistant",
    target_app_name: str = "Notes",
    target_app_path: str = "/System/Applications/Notes.app",
    target_button_match: str = "Start Voice",
    target_chat: str = "",
    sound_feedback: bool = True,
) -> tuple[bool, str]:
    """Dispatch the verified wake action on macOS without shell invocation."""
    if mode not in VALID_TRIGGER_MODES:
        raise ValueError(f"Unsupported trigger mode '{mode}'")

    if mode == "shortcut":
        safe_shortcut = validate_safe_arg("shortcut_name", shortcut_name)
        if not safe_shortcut:
            return False, "shortcut_name is empty."
        try:
            proc = subprocess.run(
                [MACOS_SHORTCUTS, "run", safe_shortcut],
                capture_output=True,
                text=True,
                timeout=15,
            )
        except FileNotFoundError:
            return False, f"macOS shortcuts binary not found at {MACOS_SHORTCUTS}."
        except subprocess.TimeoutExpired:
            return False, f"Apple Shortcut '{safe_shortcut}' timed out (15s)."

        if proc.returncode == 0:
            if sound_feedback:
                play_sound("Ping")
            return True, f"Apple Shortcut '{safe_shortcut}' executed."
        return False, f"Failed to run Apple Shortcut '{safe_shortcut}': {proc.stderr.strip()}"

    safe_app_name = validate_safe_arg("target_app_name", target_app_name)
    safe_app_path = validate_safe_arg("target_app_path", target_app_path, disallow_parent_ref=True)
    safe_button = validate_safe_arg("target_button_match", target_button_match)
    safe_chat = validate_safe_arg("target_chat", target_chat)

    base_flags: list[str] = []
    if safe_app_name:
        base_flags.extend(["--app-name", safe_app_name])
    if safe_app_path:
        base_flags.extend(["--app-path", safe_app_path])

    if mode == "unmute":
        try:
            proc = _run_ax_trigger(*base_flags, "--unmute", timeout=5.0)
        except FileNotFoundError as exc:
            return False, str(exc)
        except subprocess.TimeoutExpired:
            return False, "Native AX unmute trigger timed out (5s)."

        out = proc.stdout.strip()
        if proc.returncode == 0 and out == "TOGGLED_MUTE":
            if sound_feedback:
                play_sound("Ping")
            return True, f"Activated '{safe_app_name}' and sent Option+M toggle."
        if out == "ERR_NO_ACCESSIBILITY":
            return (
                False,
                "macOS Accessibility permission missing. Enable it in System Settings > Privacy & Security > Accessibility.",
            )
        return False, f"Failed to send Option+M: {out or proc.stderr.strip()}"

    extra_args = list(base_flags)
    if safe_button:
        extra_args.extend(["--button", safe_button])
    if safe_chat:
        extra_args.extend(["--chat", safe_chat])

    try:
        proc = _run_ax_trigger(*extra_args, timeout=12.0)
    except FileNotFoundError as exc:
        return False, str(exc)
    except subprocess.TimeoutExpired:
        return False, "Native AX trigger timed out (12s)."

    out = proc.stdout.strip()
    err = proc.stderr.strip()

    if out in ("ERR_NO_PROC", "ERR_NO_WINDOW") or out.startswith("CHAT_NOT_FOUND:") or out.startswith("NOT_FOUND:"):
        if out in ("ERR_NO_PROC", "ERR_NO_WINDOW") and safe_app_path:
            _ensure_app_open(safe_app_path)
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            time.sleep(1.0)
            try:
                proc = _run_ax_trigger(*extra_args, timeout=12.0)
            except subprocess.TimeoutExpired:
                continue
            out = proc.stdout.strip()
            err = proc.stderr.strip()
            if out.startswith("CLICKED:") or out.startswith("ALREADY_ACTIVE:") or out == "ERR_NO_ACCESSIBILITY":
                break
            if out == "ERR_NO_WINDOW" and safe_app_path:
                _ensure_app_open(safe_app_path)

    if out == "ERR_NO_ACCESSIBILITY":
        return (
            False,
            "macOS Accessibility permission missing. Enable it in System Settings > Privacy & Security > Accessibility.",
        )
    if out.startswith("CLICKED:"):
        if sound_feedback:
            play_sound("Ping")
        return True, f"Triggered '{safe_app_name}' ({out.removeprefix('CLICKED:').strip()})."
    if out.startswith("ALREADY_ACTIVE:"):
        if sound_feedback:
            play_sound("Pop")
        return True, f"Voice session already active ({out.removeprefix('ALREADY_ACTIVE:').strip()})."
    if out.startswith("CHAT_NOT_FOUND:"):
        missing = out.removeprefix("CHAT_NOT_FOUND:").strip()
        return False, f"Target chat '{missing}' not found in sidebar (run 'python -m src.trigger --inspect')."
    if out.startswith("NOT_FOUND:"):
        count = out.removeprefix("NOT_FOUND:").strip()
        return False, f"Activated '{safe_app_name}' ({count} controls scanned), target button '{safe_button}' not found."
    if out == "ERR_NO_WINDOW":
        return False, f"Application '{safe_app_name}' is running with no open window."
    return False, f"Trigger failed: {out or err}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Test macOS trigger dispatch directly.")
    parser.add_argument("--mode", choices=VALID_TRIGGER_MODES, default=None)
    parser.add_argument("--shortcut-name", default=None)
    parser.add_argument("--app-name", default=None)
    parser.add_argument("--app-path", default=None)
    parser.add_argument("--button", default=None)
    parser.add_argument("--chat", "--target-chat", dest="target_chat", default=None)
    parser.add_argument("--no-sound", action="store_true")
    parser.add_argument("--inspect", action="store_true", help="Inspect Accessibility controls in target app.")
    args = parser.parse_args(argv)

    cfg = load_config()
    mode = args.mode or cfg.trigger_mode
    shortcut_name = args.shortcut_name if args.shortcut_name is not None else cfg.shortcut_name
    app_name = args.app_name if args.app_name is not None else cfg.target_app_name
    app_path = args.app_path if args.app_path is not None else cfg.target_app_path
    button = args.button if args.button is not None else cfg.target_button_match
    target_chat = args.target_chat if args.target_chat is not None else cfg.target_chat

    if args.inspect:
        proc = _run_ax_trigger("--app-name", validate_safe_arg("app_name", app_name), "--inspect", timeout=10.0)
        print(proc.stdout.strip() or proc.stderr.strip() or "(no output)")
        return proc.returncode

    ok, msg = trigger_action(
        mode=mode,
        shortcut_name=shortcut_name,
        target_app_name=app_name,
        target_app_path=app_path,
        target_button_match=button,
        target_chat=target_chat,
        sound_feedback=not args.no_sound,
    )
    prefix = "OK" if ok else "WARN"
    print(f"[{prefix}] {msg}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
