"""Dual-engine offline wake-word daemon with local ONNX speaker voiceprint lock."""
from __future__ import annotations

import argparse
import queue
import signal
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

from src.config import (
    CHUNK_SAMPLES,
    SAMPLE_RATE,
    VALID_TRIGGER_MODES,
    VoiceTriggerConfig,
    get_keywords_path,
    get_voiceprint_path,
    load_config,
)
from src.download_models import ensure_models
from src.dsp import DynamicAGC
from src.trigger import trigger_action, validate_safe_arg
from src.voiceprint import VoiceprintVerifier


def now_str() -> str:
    return datetime.now().strftime("%H:%M:%S")


def list_input_devices() -> None:
    import sounddevice as sd  # type: ignore

    print("\nAvailable input microphones:")
    for idx, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0:
            default_mark = " (DEFAULT)" if idx == sd.default.device[0] else ""
            print(f"  [{idx}] {dev['name']}{default_mark}")


def get_active_device_name(device: int | None) -> str:
    import sounddevice as sd  # type: ignore

    try:
        idx = device if device is not None else sd.default.device[0]
        if idx is not None and idx >= 0:
            return str(sd.query_devices(idx)["name"])
    except Exception:
        pass
    return "Default System Mic"


def build_kws_spotter(kws_dir: Path, keywords_file: Path):
    import sherpa_onnx  # type: ignore

    return sherpa_onnx.KeywordSpotter(
        tokens=str(kws_dir / "tokens.txt"),
        encoder=str(kws_dir / "encoder-epoch-12-avg-2-chunk-16-left-64.onnx"),
        decoder=str(kws_dir / "decoder-epoch-12-avg-2-chunk-16-left-64.onnx"),
        joiner=str(kws_dir / "joiner-epoch-12-avg-2-chunk-16-left-64.onnx"),
        keywords_file=str(keywords_file),
        num_threads=2,
        provider="cpu",
    )


def apply_and_validate_cli_overrides(cfg: VoiceTriggerConfig, args: argparse.Namespace) -> VoiceTriggerConfig:
    """Apply CLI flags onto VoiceTriggerConfig and enforce full bounds & argument safety before startup."""
    if args.wake_threshold is not None:
        cfg.wake_threshold = args.wake_threshold
    if args.voice_threshold is not None:
        cfg.voice_threshold = args.voice_threshold
    if args.gain is not None:
        cfg.mic_gain = args.gain
    if args.cooldown is not None:
        cfg.cooldown_seconds = args.cooldown
    if args.mode is not None:
        cfg.trigger_mode = args.mode
    if args.shortcut_name is not None:
        cfg.shortcut_name = args.shortcut_name
    if args.app_name is not None:
        cfg.target_app_name = args.app_name
    if args.app_path is not None:
        cfg.target_app_path = args.app_path
    if args.button is not None:
        cfg.target_button_match = args.button
    if args.target_chat is not None:
        cfg.target_chat = args.target_chat

    cfg.validate()
    validate_safe_arg("shortcut_name", cfg.shortcut_name)
    validate_safe_arg("target_app_name", cfg.target_app_name)
    validate_safe_arg("target_app_path", cfg.target_app_path, disallow_parent_ref=True)
    validate_safe_arg("target_button_match", cfg.target_button_match)
    validate_safe_arg("target_chat", cfg.target_chat)
    return cfg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="100% offline macOS wake-word listener with local ONNX speaker voiceprint lock."
    )
    parser.add_argument("--wake-threshold", type=float, default=None)
    parser.add_argument("--voice-threshold", type=float, default=None)
    parser.add_argument("--gain", type=float, default=None, help="Max DynamicAGC gain multiplier (0.5-10.0).")
    parser.add_argument("--cooldown", type=float, default=None)
    parser.add_argument("--mode", choices=VALID_TRIGGER_MODES, default=None)
    parser.add_argument("--shortcut-name", type=str, default=None)
    parser.add_argument("--app-name", type=str, default=None)
    parser.add_argument("--app-path", type=str, default=None)
    parser.add_argument("--button", type=str, default=None)
    parser.add_argument("--target-chat", "--chat", dest="target_chat", type=str, default=None)
    parser.add_argument("--device", type=int, default=None)
    parser.add_argument("--list-devices", action="store_true", help="List available input devices and exit.")
    parser.add_argument("--no-voiceprint", action="store_true", help="Disable biometric lock (accept any speaker).")
    parser.add_argument("--dry-run", action="store_true", help="Log scores only without dispatching trigger action.")
    parser.add_argument("--no-sound", action="store_true", help="Disable macOS Ping/Pop audio confirmation.")
    args = parser.parse_args(argv)

    if args.list_devices:
        list_input_devices()
        return 0

    cfg = apply_and_validate_cli_overrides(load_config(), args)
    device = args.device if args.device is not None else (cfg.input_device if isinstance(cfg.input_device, int) else None)

    import sounddevice as sd  # type: ignore
    from openwakeword.model import Model as OpenWakeWordModel  # type: ignore

    models = ensure_models()
    keywords_file = get_keywords_path()
    vp_path = get_voiceprint_path()

    require_vp = cfg.require_voiceprint and not args.no_voiceprint
    verifier: VoiceprintVerifier | None = None
    if require_vp:
        if not vp_path.is_file():
            print(
                f"[WARN] Voiceprint profile not found at {vp_path}.\n"
                "       Run 'python -m src.enroll' first to record 5 owner samples,\n"
                "       or pass '--no-voiceprint' to test wake-word detection without biometric lock."
            )
            return 1
        verifier = VoiceprintVerifier(model_path=models["speaker"], profile_path=vp_path)

    print("Loading dual offline wake-word engines (sherpa-onnx KWS + openWakeWord ONNX)...")
    kws = build_kws_spotter(models["kws_dir"], keywords_file)
    kws_stream = kws.create_stream()

    oww = OpenWakeWordModel(
        wakeword_models=[str(models["hey_jarvis"])],
        melspec_model_path=str(models["melspectrogram"]),
        embedding_model_path=str(models["embedding"]),
        inference_framework="onnx",
    )

    chunks_in_buffer = max(10, int((cfg.buffer_seconds * SAMPLE_RATE) / CHUNK_SAMPLES))
    verify_samples = int(cfg.verify_window_seconds * SAMPLE_RATE)
    ring_buffer: deque[np.ndarray] = deque(maxlen=chunks_in_buffer)

    audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=64)
    stop_event = threading.Event()

    def handle_sig(_signum: int, _frame: object) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    def audio_callback(indata: np.ndarray, _frames: int, _time_info: object, _status: object) -> None:
        chunk = indata[:, 0].copy()
        try:
            audio_queue.put_nowait(chunk)
        except queue.Full:
            pass

    last_action_ts = 0.0
    trigger_lock = threading.Lock()

    def run_trigger_async() -> None:
        with trigger_lock:
            try:
                ok, msg = trigger_action(
                    mode=cfg.trigger_mode,
                    shortcut_name=cfg.shortcut_name,
                    target_app_name=cfg.target_app_name,
                    target_app_path=cfg.target_app_path,
                    target_button_match=cfg.target_button_match,
                    target_chat=cfg.target_chat,
                    sound_feedback=cfg.sound_feedback and not args.no_sound,
                )
            except Exception as exc:
                ok, msg = False, f"Trigger execution error: {exc}"
            badge = "OK" if ok else "WARN"
            print(f"[{now_str()}] [{badge}] {msg}", flush=True)

    mic_name = get_active_device_name(device)
    vp_status = f"ENABLED (threshold={cfg.voice_threshold:.2f})" if verifier else "DISABLED"
    print("\n========================================================")
    print("  macOS VOICEPRINT WAKE TRIGGER ACTIVE (100% OFFLINE)")
    print(f"  Microphone     : {mic_name} (DynamicAGC max {cfg.mic_gain:.1f}x)")
    print(f"  Keywords file  : {keywords_file.name}")
    print(f"  Voiceprint lock: {vp_status}")
    print(f"  Trigger mode   : {cfg.trigger_mode}" + (" [DRY-RUN]" if args.dry_run else ""))
    print("  Press Ctrl+C to stop.")
    print("========================================================\n", flush=True)

    peak_oww = 0.0
    last_meter_ts = 0.0
    start_ts = time.monotonic()
    startup_max_rms = 0.0
    startup_logged = False
    is_tty = sys.stdout.isatty()
    agc = DynamicAGC(max_gain=cfg.mic_gain)

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=CHUNK_SAMPLES,
        device=device,
        callback=audio_callback,
    ):
        while not stop_event.is_set():
            try:
                raw_chunk = audio_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            raw_rms = float(np.sqrt(np.mean((raw_chunk.astype(np.float32) / 32768.0) ** 2) + 1e-12))
            if not startup_logged:
                if raw_rms > startup_max_rms:
                    startup_max_rms = raw_rms
                if (time.monotonic() - start_ts) >= 3.0:
                    startup_logged = True
                    if startup_max_rms < 1e-6:
                        print(
                            f"[{now_str()}] [WARN] Audio signal is zero — verify macOS Microphone permission.",
                            flush=True,
                        )
                    else:
                        print(
                            f"[{now_str()}] [OK] Audio stream active (raw_max_rms={startup_max_rms:.4f}, agc_max={cfg.mic_gain:.1f}x)",
                            flush=True,
                        )

            ring_buffer.append(raw_chunk)
            boosted_f32, boosted_i16 = agc.process(raw_chunk)

            kws_stream.accept_waveform(SAMPLE_RATE, boosted_f32)
            kws_hit = ""
            while kws.is_ready(kws_stream):
                kws.decode_stream(kws_stream)
                res = kws.get_result(kws_stream)
                if res:
                    kws_hit = res.strip()
                    kws.reset_stream(kws_stream)
                    break

            predictions = oww.predict(boosted_i16)
            oww_score = float(max(predictions.values())) if predictions else 0.0
            if oww_score > peak_oww:
                peak_oww = oww_score

            now = time.monotonic()

            if is_tty and (now - last_meter_ts) >= 0.12:
                rms = float(np.sqrt(np.mean(boosted_f32 * boosted_f32) + 1e-12))
                bars = min(10, int(rms * 45))
                meter = "#" * bars + "-" * (10 - bars)
                sys.stdout.write(
                    f"\rMic [{meter}] | AGC {cfg.mic_gain:.1f}x | OWW: {oww_score:.2f} (peak {peak_oww:.2f}) | KWS: ready   "
                )
                sys.stdout.flush()
                last_meter_ts = now
                if oww_score < 0.05 and (now - last_action_ts) > 3.0:
                    peak_oww *= 0.94

            detected_label = ""
            if kws_hit:
                detected_label = f"KWS:'{kws_hit}'"
            elif oww_score >= cfg.wake_threshold:
                detected_label = f"OWW:{oww_score:.2f}"

            if detected_label and (now - last_action_ts) >= cfg.cooldown_seconds:
                if is_tty:
                    sys.stdout.write("\n")
                    sys.stdout.flush()
                peak_oww = 0.0

                if verifier is not None:
                    recent_audio = np.concatenate(list(ring_buffer))
                    if recent_audio.size > verify_samples:
                        recent_audio = recent_audio[-verify_samples:]

                    try:
                        matched, vp_score, details = verifier.verify(
                            recent_audio,
                            threshold=cfg.voice_threshold,
                        )
                    except Exception as exc:
                        print(f"[{now_str()}] [WARN] Voiceprint verification error: {exc}", flush=True)
                        oww.reset()
                        kws.reset_stream(kws_stream)
                        last_action_ts = now - max(0.0, cfg.cooldown_seconds - 1.5)
                        continue

                    if not matched:
                        print(
                            f"[{now_str()}] [REJECT] Unauthorized speaker | {detected_label} | "
                            f"score={vp_score:.3f} (centroid={details['centroid_sim']:.3f}, "
                            f"max={details['max_sample_sim']:.3f} < {cfg.voice_threshold:.2f})",
                            flush=True,
                        )
                        oww.reset()
                        kws.reset_stream(kws_stream)
                        last_action_ts = now - max(0.0, cfg.cooldown_seconds - 2.0)
                        continue

                    print(
                        f"[{now_str()}] [VERIFIED] Owner voice matched | {detected_label} | "
                        f"score={vp_score:.3f} (>= {cfg.voice_threshold:.2f})",
                        flush=True,
                    )
                else:
                    print(f"[{now_str()}] [DETECTED] {detected_label}", flush=True)

                last_action_ts = now
                oww.reset()
                kws.reset_stream(kws_stream)
                ring_buffer.clear()

                if not args.dry_run:
                    threading.Thread(target=run_trigger_async, daemon=True).start()

    print("\nmacOS Voiceprint Wake Trigger stopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
