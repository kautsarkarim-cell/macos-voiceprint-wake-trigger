"""Configuration, environment loading, and validation for macOS Voiceprint Wake Trigger."""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
EXAMPLE_CONFIG_PATH = PROJECT_ROOT / "examples" / "config.example.json"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"
DEFAULT_VOICEPRINT_PATH = DATA_DIR / "voiceprint.npz"
DEFAULT_KEYWORDS_PATH = PROJECT_ROOT / "keywords.txt"
EXAMPLE_KEYWORDS_PATH = PROJECT_ROOT / "keywords.example.txt"

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 1280  # 80 ms @ 16 kHz (required by openWakeWord)
VALID_TRIGGER_MODES: tuple[str, ...] = ("shortcut", "app", "unmute")

MODEL_FILES: dict[str, dict[str, str]] = {
    "melspectrogram": {
        "filename": "melspectrogram.onnx",
        "url": "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/melspectrogram.onnx",
    },
    "embedding": {
        "filename": "embedding_model.onnx",
        "url": "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/embedding_model.onnx",
    },
    "hey_jarvis": {
        "filename": "hey_jarvis_v0.1.onnx",
        "url": "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/hey_jarvis_v0.1.onnx",
    },
    "speaker": {
        "filename": "nemo_en_titanet_small.onnx",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/nemo_en_titanet_small.onnx",
    },
}

KWS_MODEL_DIR_NAME = "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
KWS_MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/"
    "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2"
)


def _strip_matching_quotes(val: str) -> str:
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
        return val[1:-1]
    return val


def load_dotenv_defaults(env_path: Path | None = None) -> dict[str, str]:
    """Read key=value defaults from .env without mutating os.environ."""
    path = env_path or (PROJECT_ROOT / ".env")
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, val = line.split("=", 1)
        key = key.strip()
        val = _strip_matching_quotes(val.strip())
        if key:
            values[key] = val
    return values


def get_setting(key: str, default: str, dotenv: dict[str, str] | None = None) -> str:
    """Resolve configuration value with priority: process env > .env > default."""
    if key in os.environ and os.environ[key].strip():
        return os.environ[key].strip()
    env_map = dotenv if dotenv is not None else load_dotenv_defaults()
    if key in env_map and env_map[key].strip():
        return env_map[key].strip()
    return default


def resolve_path(raw_path: str | Path, base_dir: Path | None = None) -> Path:
    """Resolve relative paths against base_dir (defaults to PROJECT_ROOT)."""
    candidate = Path(raw_path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    root = base_dir if base_dir is not None else PROJECT_ROOT
    return (root / candidate).resolve()


def _require_finite_range(name: str, val: Any, low: float, high: float) -> None:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ValueError(f"{name} must be a finite number (got {val!r})")
    if not (low <= float(val) <= high):
        raise ValueError(f"{name} must be between {low} and {high} (got {val})")


@dataclass
class VoiceTriggerConfig:
    wake_threshold: float = 0.18
    voice_threshold: float = 0.45
    mic_gain: float = 2.5
    cooldown_seconds: float = 6.0
    buffer_seconds: float = 3.0
    verify_window_seconds: float = 2.5
    trigger_mode: str = "shortcut"  # "shortcut" | "app" | "unmute"
    shortcut_name: str = "Run Assistant"
    target_app_name: str = "Notes"
    target_app_path: str = "/System/Applications/Notes.app"
    target_button_match: str = "Start Voice"
    target_chat: str = ""
    sound_feedback: bool = True
    input_device: int | str | None = None
    require_voiceprint: bool = True

    def validate(self) -> None:
        _require_finite_range("wake_threshold", self.wake_threshold, 0.01, 0.99)
        _require_finite_range("voice_threshold", self.voice_threshold, 0.10, 0.99)
        _require_finite_range("mic_gain", self.mic_gain, 0.5, 10.0)
        _require_finite_range("cooldown_seconds", self.cooldown_seconds, 0.5, 120.0)
        _require_finite_range("buffer_seconds", self.buffer_seconds, 1.0, 10.0)
        _require_finite_range("verify_window_seconds", self.verify_window_seconds, 0.8, 10.0)
        if self.verify_window_seconds > self.buffer_seconds:
            raise ValueError("verify_window_seconds cannot exceed buffer_seconds")
        if self.trigger_mode not in VALID_TRIGGER_MODES:
            raise ValueError(
                f"Invalid trigger_mode '{self.trigger_mode}'. Choose from: {', '.join(VALID_TRIGGER_MODES)}"
            )


def get_config_path() -> Path:
    return resolve_path(get_setting("VOICE_TRIGGER_CONFIG", str(DEFAULT_CONFIG_PATH)))


def get_voiceprint_path() -> Path:
    return resolve_path(get_setting("VOICE_TRIGGER_PROFILE", str(DEFAULT_VOICEPRINT_PATH)))


def get_keywords_path() -> Path:
    if DEFAULT_KEYWORDS_PATH.is_file():
        return DEFAULT_KEYWORDS_PATH
    return EXAMPLE_KEYWORDS_PATH


def load_config(path: Path | None = None, create_if_missing: bool = False) -> VoiceTriggerConfig:
    """Load and validate VoiceTriggerConfig with priority: process env > config.json > .env > defaults."""
    dotenv = load_dotenv_defaults()
    cfg_path = resolve_path(path) if path is not None else get_config_path()

    raw: dict[str, Any] = {}
    if cfg_path.is_file():
        loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"Config file must contain a JSON object: {cfg_path}")
        raw = {k: v for k, v in loaded.items() if k in VoiceTriggerConfig.__dataclass_fields__}

    env_map = {
        "trigger_mode": "VOICE_TRIGGER_MODE",
        "shortcut_name": "VOICE_TRIGGER_SHORTCUT",
        "target_app_name": "VOICE_TRIGGER_APP_NAME",
        "target_app_path": "VOICE_TRIGGER_APP_PATH",
    }
    for field_name, env_key in env_map.items():
        # Explicit process env always overrides config.json
        proc_val = os.environ.get(env_key, "").strip()
        if proc_val:
            raw[field_name] = proc_val
        elif field_name not in raw:
            dotenv_val = dotenv.get(env_key, "").strip()
            if dotenv_val:
                raw[field_name] = dotenv_val

    cfg = VoiceTriggerConfig(**raw)
    cfg.validate()
    if create_if_missing and not cfg_path.exists():
        save_config(cfg, cfg_path)
    return cfg


def save_config(cfg: VoiceTriggerConfig, path: Path | None = None) -> Path:
    """Persist validated config JSON."""
    cfg.validate()
    cfg_path = resolve_path(path) if path is not None else get_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return cfg_path
