"""Interactive 5-sample owner voiceprint enrollment and live verification tester."""
from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np

from src.config import SAMPLE_RATE, get_voiceprint_path, load_config, save_config
from src.download_models import ensure_models
from src.dsp import audio_rms, calibrate_threshold
from src.voiceprint import VoiceprintVerifier

ENROLL_PROMPTS: list[tuple[str, str]] = [
    ("Sample 1/5", 'Speak naturally: "Hey Jarvis"'),
    ("Sample 2/5", 'Speak slightly faster: "Hey Jarvis"'),
    ("Sample 3/5", 'Speak from normal desk distance: "Hey Jarvis"'),
    ("Sample 4/5", 'Speak a short phrase: "Hey Jarvis, check today\'s schedule"'),
    ("Sample 5/5", 'Speak a short phrase: "Hey Jarvis, open my morning notes"'),
]


def validate_duration(duration: float) -> float:
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration):
        raise ValueError(f"duration must be a finite number (got {duration!r})")
    if not (0.5 <= float(duration) <= 15.0):
        raise ValueError(f"duration must be between 0.5 and 15.0 seconds (got {duration})")
    return float(duration)


def list_input_devices() -> None:
    import sounddevice as sd  # type: ignore

    print("\nAvailable input microphones:")
    for idx, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0:
            default_mark = " (DEFAULT)" if idx == sd.default.device[0] else ""
            print(f"  [{idx}] {dev['name']}{default_mark}")


def record_clip(duration: float = 3.0, device: int | str | None = None) -> np.ndarray:
    import sounddevice as sd  # type: ignore

    safe_dur = validate_duration(duration)
    frames = int(SAMPLE_RATE * safe_dur)
    audio = sd.rec(frames, samplerate=SAMPLE_RATE, channels=1, dtype="int16", device=device)
    sd.wait()
    return audio[:, 0].copy()


def run_enrollment(device: int | str | None = None, duration: float = 3.0) -> None:
    safe_dur = validate_duration(duration)
    ensure_models()
    verifier = VoiceprintVerifier()

    print("\n=== OWNER VOICEPRINT ENROLLMENT (100% LOCAL) ===")
    print("Recording 5 short clips so ONLY your voice unlocks the wake trigger.")
    print("All biometric vectors stay local in data/voiceprint.npz (chmod 600).\n")

    embeddings: list[np.ndarray] = []
    for label, prompt in ENROLL_PROMPTS:
        while True:
            input(f"[{label}] Press ENTER to record ({safe_dur:.0f}s) -> {prompt} ")
            print("  [REC] Listening...")
            clip = record_clip(duration=safe_dur, device=device)
            rms = audio_rms(clip)
            if rms < 0.008:
                print(f"  [WARN] Audio too quiet (RMS={rms:.4f}). Check mic permissions and retry.\n")
                continue
            try:
                emb = verifier.extract_embedding(clip)
                embeddings.append(emb)
                print(f"  [OK] Sample accepted (RMS={rms:.4f}).\n")
                break
            except Exception as exc:
                print(f"  [WARN] Failed to extract embedding ({exc}). Please retry.\n")

    saved_path = verifier.save_profile(embeddings)
    min_sim, avg_sim, recommended_threshold = calibrate_threshold(embeddings)

    cfg = load_config()
    cfg.voice_threshold = recommended_threshold
    if device is not None:
        cfg.input_device = device
    save_config(cfg)

    print("====================================================")
    print(f"Voiceprint saved (chmod 600) : {saved_path}")
    print(f"Owner self-consistency       : min={min_sim:.3f}, avg={avg_sim:.3f}")
    print(f"Calibrated threshold         : {recommended_threshold:.2f} (saved to config.json)")
    print("====================================================")
    print("\nNext: run 'python -m src.enroll --test' to test your voice vs another speaker.")


def run_verification_test(device: int | str | None = None, duration: float = 2.5) -> None:
    safe_dur = validate_duration(duration)
    ensure_models()
    cfg = load_config()
    verifier = VoiceprintVerifier()
    if not verifier.has_profile:
        print(f"Voiceprint not found at {get_voiceprint_path()}. Run 'python -m src.enroll' first.")
        sys.exit(1)

    print(f"\n=== LIVE VOICEPRINT VERIFICATION TEST (threshold={cfg.voice_threshold:.2f}) ===")
    print("Test your own voice, then test another speaker or YouTube playback. Press Ctrl+C to exit.\n")
    try:
        while True:
            input(f"Press ENTER to record test clip ({safe_dur:.1f}s)...")
            print("  [REC] Listening...")
            clip = record_clip(duration=safe_dur, device=device)
            ok, score, details = verifier.verify(clip, threshold=cfg.voice_threshold)
            badge = "MATCH (Owner)" if ok else "REJECT (Unauthorized Speaker)"
            print(
                f"  [{badge}] score={score:.3f} "
                f"(centroid={details['centroid_sim']:.3f}, max={details['max_sample_sim']:.3f}, "
                f"threshold={cfg.voice_threshold:.2f})\n"
            )
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\nVerification test finished.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Enroll or test your local speaker voiceprint.")
    parser.add_argument("--test", action="store_true", help="Test live microphone audio against saved voiceprint.")
    parser.add_argument("--list-devices", action="store_true", help="List available input microphones.")
    parser.add_argument("--device", type=int, default=None, help="Optional input device index.")
    parser.add_argument("--duration", type=float, default=3.0, help="Recording duration per clip in seconds (0.5-15.0).")
    args = parser.parse_args(argv)

    validate_duration(args.duration)

    if args.list_devices:
        list_input_devices()
        return 0
    if args.test:
        run_verification_test(device=args.device, duration=min(args.duration, 2.5))
    else:
        run_enrollment(device=args.device, duration=args.duration)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
