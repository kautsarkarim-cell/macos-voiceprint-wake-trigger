"""Local ONNX Speaker Voiceprint Verification (NVIDIA NeMo TitaNet-Small via sherpa-onnx)."""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from src.config import MODELS_DIR, SAMPLE_RATE, get_voiceprint_path
from src.dsp import (
    DynamicAGC,
    calibrate_threshold,
    int16_to_float32,
    l2_normalize,
    score_voiceprint_embedding,
    trim_silence,
)


def save_voiceprint_npz(embeddings: list[np.ndarray], target: Path) -> tuple[np.ndarray, np.ndarray]:
    """Atomically save L2-normalized owner embeddings + centroid with 0600 permissions (no TOCTOU race)."""
    if not embeddings:
        raise ValueError("At least one embedding is required to save a voiceprint profile.")

    target_resolved = Path(target).expanduser().resolve()
    target_resolved.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(target_resolved.parent, 0o700)

    mat = np.stack([l2_normalize(e) for e in embeddings], axis=0).astype(np.float32)
    centroid = l2_normalize(np.mean(mat, axis=0))

    # Create temp file atomically with 0600 mode before writing any biometric vector
    fd, tmp_name = tempfile.mkstemp(prefix=".voiceprint_", suffix=".tmp", dir=str(target_resolved.parent))
    tmp_path = Path(tmp_name)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as fh:
            # Passing a binary file handle prevents NumPy from appending an unexpected ".npz" suffix
            np.savez(fh, centroid=centroid, samples=mat)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_resolved)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return centroid, mat


def load_voiceprint_npz(target: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load saved voiceprint profile strictly with allow_pickle=False and shape/finiteness checks."""
    target_resolved = Path(target).expanduser().resolve()
    if not target_resolved.is_file():
        raise FileNotFoundError(
            f"Voiceprint profile not found at {target_resolved}. Run 'python -m src.enroll' first."
        )
    with np.load(target_resolved, allow_pickle=False) as data:
        if "centroid" not in data or "samples" not in data:
            raise ValueError(f"Corrupt voiceprint profile (missing keys): {target_resolved}")
        raw_centroid = np.asarray(data["centroid"], dtype=np.float32)
        raw_samples = np.asarray(data["samples"], dtype=np.float32)

    if raw_centroid.ndim != 1 or raw_samples.ndim != 2:
        raise ValueError(f"Invalid voiceprint tensor dimensions in {target_resolved}")
    if raw_samples.shape[0] == 0 or raw_samples.shape[1] != raw_centroid.shape[0]:
        raise ValueError(f"Voiceprint centroid/samples dimension mismatch in {target_resolved}")
    if not (np.all(np.isfinite(raw_centroid)) and np.all(np.isfinite(raw_samples))):
        raise ValueError(f"Voiceprint contains non-finite values: {target_resolved}")

    centroid = l2_normalize(raw_centroid)
    if float(np.linalg.norm(centroid)) <= 1e-6:
        raise ValueError(f"Voiceprint centroid has zero norm: {target_resolved}")

    samples = np.stack([l2_normalize(row) for row in raw_samples], axis=0)
    return centroid, samples


class VoiceprintVerifier:
    """Offline speaker embedding extractor and biometric verifier using TitaNet-Small ONNX."""

    def __init__(
        self,
        model_path: Path | None = None,
        profile_path: Path | None = None,
        num_threads: int = 2,
    ) -> None:
        try:
            import sherpa_onnx  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "sherpa-onnx is required for ONNX speaker embedding extraction. "
                "Install dependencies with: pip install -r requirements.txt"
            ) from exc

        self.model_path = model_path or (MODELS_DIR / "nemo_en_titanet_small.onnx")
        self.profile_path = profile_path or get_voiceprint_path()

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Speaker ONNX model missing: {self.model_path}. "
                "Run 'python -m src.download_models' first."
            )

        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(self.model_path),
            num_threads=num_threads,
            debug=False,
        )
        if not cfg.validate():
            raise RuntimeError(f"Invalid sherpa-onnx config for model: {self.model_path}")

        self.extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
        self.centroid: np.ndarray | None = None
        self.samples: np.ndarray | None = None

        if self.profile_path.is_file():
            self.load_profile(self.profile_path)

    def extract_embedding(
        self,
        audio: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        do_trim: bool = True,
    ) -> np.ndarray:
        audio_f32 = int16_to_float32(audio).reshape(-1)
        if do_trim:
            audio_f32 = trim_silence(audio_f32, sample_rate=sample_rate)

        peak = float(np.max(np.abs(audio_f32))) if audio_f32.size else 0.0
        if peak > 1e-4:
            audio_f32 = (audio_f32 * (0.7 / peak)).astype(np.float32)

        stream = self.extractor.create_stream()
        stream.accept_waveform(sample_rate=sample_rate, waveform=audio_f32)
        stream.input_finished()
        if not self.extractor.is_ready(stream):
            raise RuntimeError("Audio clip too short or silent for speaker embedding extraction.")

        emb = np.asarray(self.extractor.compute(stream), dtype=np.float32)
        return l2_normalize(emb)

    def save_profile(self, embeddings: list[np.ndarray], path: Path | None = None) -> Path:
        target = path or self.profile_path
        self.centroid, self.samples = save_voiceprint_npz(embeddings, target)
        return target

    def load_profile(self, path: Path | None = None) -> None:
        target = path or self.profile_path
        self.centroid, self.samples = load_voiceprint_npz(target)

    @property
    def has_profile(self) -> bool:
        return self.centroid is not None and self.samples is not None

    def verify(
        self,
        audio: np.ndarray,
        threshold: float = 0.45,
        sample_rate: int = SAMPLE_RATE,
    ) -> tuple[bool, float, dict[str, Any]]:
        if not self.has_profile:
            raise RuntimeError("No voiceprint profile loaded. Run 'python -m src.enroll' first.")
        assert self.centroid is not None and self.samples is not None
        emb = self.extract_embedding(audio, sample_rate=sample_rate, do_trim=True)
        return score_voiceprint_embedding(
            probe_embedding=emb,
            centroid=self.centroid,
            samples=self.samples,
            threshold=threshold,
        )


def run_demo() -> dict[str, Any]:
    """Zero-download offline smoke test of DynamicAGC, silence trimming, and biometric lock scoring."""
    rng = np.random.default_rng(42)

    agc = DynamicAGC(max_gain=3.5)
    t = np.arange(SAMPLE_RATE, dtype=np.float32) / float(SAMPLE_RATE)
    quiet_pcm = (0.02 * np.sin(2.0 * np.pi * 220.0 * t) * 32767).astype(np.int16)
    shout_pcm = (0.95 * np.sin(2.0 * np.pi * 220.0 * t) * 32767).astype(np.int16)
    boosted_q, _ = agc.process(quiet_pcm)
    boosted_s, _ = agc.process(shout_pcm)

    padded = np.concatenate([
        np.zeros(int(SAMPLE_RATE * 0.6), dtype=np.float32),
        0.25 * np.sin(2.0 * np.pi * 240.0 * np.arange(int(SAMPLE_RATE * 0.8), dtype=np.float32) / SAMPLE_RATE),
        np.zeros(int(SAMPLE_RATE * 0.6), dtype=np.float32),
    ])
    trimmed = trim_silence(padded, sample_rate=SAMPLE_RATE)

    base_owner = l2_normalize(rng.normal(size=192).astype(np.float32))
    enrolled = [
        l2_normalize(base_owner + 0.25 * l2_normalize(rng.normal(size=192).astype(np.float32)))
        for _ in range(5)
    ]
    min_sim, avg_sim, threshold = calibrate_threshold(enrolled)
    centroid = l2_normalize(np.mean(np.stack(enrolled, axis=0), axis=0))
    samples = np.stack(enrolled, axis=0)

    owner_probe = l2_normalize(base_owner + 0.30 * l2_normalize(rng.normal(size=192).astype(np.float32)))
    impostor_probe = l2_normalize(rng.normal(size=192).astype(np.float32))

    owner_ok, owner_score, _ = score_voiceprint_embedding(owner_probe, centroid, samples, threshold=threshold)
    impostor_ok, impostor_score, _ = score_voiceprint_embedding(impostor_probe, centroid, samples, threshold=threshold)

    if not owner_ok or impostor_ok:
        raise RuntimeError("Demo verification assertion failed!")

    print(
        f"DEMO OK | AGC quiet_peak={float(np.max(np.abs(boosted_q))):.3f} "
        f"shout_peak={float(np.max(np.abs(boosted_s))):.3f} | "
        f"trim {len(padded)}->{len(trimmed)} samples | "
        f"threshold={threshold:.2f} (enroll min={min_sim:.3f}, avg={avg_sim:.3f}) | "
        f"OWNER=PASS ({owner_score:.3f}) vs IMPOSTOR=REJECT ({impostor_score:.3f}) | 100% offline.",
        flush=True,
    )
    return {
        "threshold": threshold,
        "owner_ok": owner_ok,
        "owner_score": owner_score,
        "impostor_ok": impostor_ok,
        "impostor_score": impostor_score,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline ONNX Speaker Voiceprint Verifier")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run zero-download DSP and owner-vs-impostor biometric scoring smoke test",
    )
    args = parser.parse_args(argv)
    if args.demo:
        run_demo()
        return 0
    parser.error("Use --demo for smoke testing, or run 'python -m src.enroll' / 'python -m src.listen'.")
    return 2


if __name__ == "__main__":
    sys.exit(main())
